#!/usr/bin/env python3
"""
SO-100 Dual Arm Gamepad Teleop

IK: placo solver with mask_dof — only shoulder_lift + elbow_flex are free.
    Target frame: gripper_frame_link (gripper tip).

Controls (DualSense):
  Right arm (gty_right_arm):
    Right stick Y (axis 3)  -> forward / backward (X)
    Right stick X (axis 2)  -> shoulder_pan left / right
    R3 + Right stick Y      -> wrist_flex up / down (IK paused)
    R1 (button 10)          -> move up (Z+)
    R2 (trigger axis 5)     -> move down (Z-)
    Square / Circle         -> wrist_roll left / right
    Triangle / Cross        -> gripper open / close

  Left arm (gty_left_arm):
    Left stick Y (axis 1)   -> forward / backward (X)
    Left stick X (axis 0)   -> shoulder_pan left / right
    L3 + Left stick Y       -> wrist_flex up / down (IK paused)
    L1 (button 9)           -> move up (Z+)
    L2 (trigger axis 4)     -> move down (Z-)
    D-pad left / right      -> wrist_roll left / right
    D-pad up / down         -> gripper open / close

  Ctrl+C -> quit

Run:
  conda run -n lerobot python gamepad_teleop.py
"""

import sys
import time
from pathlib import Path

import numpy as np
import placo
import pygame
import yaml

from lerobot.robots.so_follower import SOFollower
from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig

# ── Config ────────────────────────────────────────────────────────────────────
_HERE = Path(__file__).parent
with open(_HERE / "config.yaml") as f:
    CFG = yaml.safe_load(f)

URDF_PATH    = str(_HERE / CFG["urdf_path"])
TARGET_FRAME = CFG["target_frame"]
ALL_JOINTS   = CFG["joints"]
JOINT_LIMITS = CFG["joint_limits"]
IK_JOINTS    = CFG["ik"]["controlled_joints"]
LOCKED_JOINTS = [j for j in ALL_JOINTS if j not in IK_JOINTS]

STARTUP  = CFG["startup"]
SHUTDOWN = CFG["shutdown"]

FPS                = CFG["control"]["fps"]
POS_STEP           = CFG["control"]["pos_step"]
AXIS_SCALE         = CFG["control"]["axis_scale"]
WRIST_FLEX_STEP    = CFG["control"]["wrist_flex_step"]
WRIST_ROLL_STEP    = CFG["control"]["wrist_roll_step"]
WRIST_ROLL_LIMIT   = CFG["control"]["wrist_roll_limit"]
GRIPPER_STEP       = CFG["control"]["gripper_step"]
SHOULDER_PAN_SCALE = CFG["control"]["shoulder_pan_scale"]

GP = CFG["gamepad"]
DEADZONE = GP["deadzone"]
TRIGGER_THRESHOLD = GP.get("trigger_threshold", 0.0)


# ── Placo IK solver (per arm) ────────────────────────────────────────────────
class PlacoIK:
    """2D IK solver using placo with mask_dof to lock non-IK joints."""

    def __init__(self, urdf_path, target_frame, ik_joints, locked_joints):
        self.robot = placo.RobotWrapper(urdf_path)
        self.solver = placo.KinematicsSolver(self.robot)
        self.solver.mask_fbase(True)
        self.solver.enable_joint_limits(False)

        # Lock all joints except IK joints
        for j in locked_joints:
            self.solver.mask_dof(j)
        # Also lock gripper DOF in placo
        if "gripper" not in locked_joints:
            self.solver.mask_dof("gripper")

        self.ik_joints = ik_joints
        self.target_frame = target_frame

        # Position task for the gripper tip (position only, no orientation)
        self.pos_task = self.solver.add_position_task(
            target_frame, np.zeros(3)
        )
        self.pos_task.configure("ee_pos", "soft", 1.0)

    def set_joints(self, q_deg_dict):
        """Set all joint angles in the placo model."""
        for name, deg in q_deg_dict.items():
            self.robot.set_joint(name, np.deg2rad(deg))
        self.robot.update_kinematics()

    def get_ee_pos(self):
        """Get current gripper tip position [x, y, z] in meters."""
        return self.robot.get_T_world_frame(self.target_frame)[:3, 3]

    def solve(self, target_xyz):
        """Run one IK step toward target_xyz. Returns updated IK joint angles (degrees)."""
        self.pos_task.target_world = target_xyz
        self.solver.solve(True)
        self.robot.update_kinematics()
        return {
            j: np.rad2deg(self.robot.get_joint(j)) for j in self.ik_joints
        }


# ── Gamepad helper ────────────────────────────────────────────────────────────
def get_axis(js, axis_id):
    val = js.get_axis(axis_id)
    return val if abs(val) > DEADZONE else 0.0


# ── Arm state container ──────────────────────────────────────────────────────
class ArmState:
    def __init__(self, name, robot, ik_solver):
        self.name = name
        self.robot = robot
        self.ik = ik_solver

        # Read current joint positions
        obs = robot.get_observation()
        self.q_deg = {n: obs[f"{n}.pos"] for n in ALL_JOINTS}
        self.grip_val = obs["gripper.pos"]
        self.wrist_roll_initial = None  # set after startup
        self.target_xyz = None  # initialized after startup

    def init_target(self):
        """Initialize IK target and wrist_roll reference from current joint state."""
        self.wrist_roll_initial = self.q_deg["wrist_roll"]
        self.ik.set_joints(self.q_deg)
        self.target_xyz = self.ik.get_ee_pos().copy()

    def update(self, stick_x, stick_y, btn_up, trigger_down, stick_pressed=False):
        if stick_pressed:
            # Stick pressed: joystick Y controls wrist_flex directly, IK skipped
            if stick_y != 0.0:
                self.apply_wrist_flex(stick_y * WRIST_FLEX_STEP)
            # Re-sync IK target to current pose (so releasing stick resumes smoothly)
            self.ik.set_joints(self.q_deg)
            self.target_xyz = self.ik.get_ee_pos().copy()
            return

        # Shoulder pan (direct joint control)
        if stick_x != 0.0:
            lo, hi = JOINT_LIMITS["shoulder_pan"]
            self.q_deg["shoulder_pan"] = np.clip(
                self.q_deg["shoulder_pan"] + stick_x * SHOULDER_PAN_SCALE, lo, hi
            )

        # Update target position
        if btn_up:
            self.target_xyz[2] += POS_STEP       # Z+
        if trigger_down > TRIGGER_THRESHOLD:
            self.target_xyz[2] -= POS_STEP       # Z-
        self.target_xyz[0] += -stick_y * AXIS_SCALE  # X (stick forward = negative)

        # Sync locked joints in placo, then solve IK
        self.ik.set_joints(self.q_deg)
        ik_result = self.ik.solve(self.target_xyz)

        # Apply IK result (only shoulder_lift, elbow_flex)
        for j, deg in ik_result.items():
            lo, hi = JOINT_LIMITS[j]
            self.q_deg[j] = np.clip(deg, lo, hi)

        # Sync target to actual reachable position
        self.ik.set_joints(self.q_deg)
        self.target_xyz = self.ik.get_ee_pos().copy()

    def apply_wrist_flex(self, delta):
        lo, hi = JOINT_LIMITS["wrist_flex"]
        self.q_deg["wrist_flex"] = np.clip(
            self.q_deg["wrist_flex"] + delta, lo, hi
        )

    def apply_wrist_roll(self, delta):
        lo = self.wrist_roll_initial - WRIST_ROLL_LIMIT
        hi = self.wrist_roll_initial + WRIST_ROLL_LIMIT
        self.q_deg["wrist_roll"] = np.clip(
            self.q_deg["wrist_roll"] + delta, lo, hi
        )

    def apply_gripper(self, delta):
        self.grip_val = np.clip(self.grip_val + delta, 0.0, 100.0)

    def send(self):
        action = {f"{n}.pos": float(self.q_deg[n]) for n in ALL_JOINTS}
        action["gripper.pos"] = float(self.grip_val)
        self.robot.send_action(action)

    def status_str(self):
        sp = self.q_deg["shoulder_pan"]
        sl = self.q_deg["shoulder_lift"]
        ef = self.q_deg["elbow_flex"]
        wf = self.q_deg["wrist_flex"]
        wr = self.q_deg["wrist_roll"]
        return f"SP={sp:+6.1f} SL={sl:+6.1f} EF={ef:+6.1f} WF={wf:+6.1f} WR={wr:+6.1f} G={self.grip_val:5.1f}"


# ── Connect one arm ──────────────────────────────────────────────────────────
def connect_arm(arm_cfg, label):
    print(f"{label} 연결 중 ({arm_cfg['robot_id']})...")
    config = SOFollowerRobotConfig(
        port=arm_cfg["port"],
        id=arm_cfg["robot_id"],
        use_degrees=True,
    )
    robot = SOFollower(config)
    robot.connect(calibrate=False)

    ik_solver = PlacoIK(URDF_PATH, TARGET_FRAME, IK_JOINTS, LOCKED_JOINTS)

    print(f"{label} 연결 완료!")
    return ArmState(label, robot, ik_solver)


# ── Smooth movement ──────────────────────────────────────────────────────────
def smooth_move(arms, target_pose, target_grip, duration, label="이동"):
    """Smoothly interpolate all arms to a target pose."""
    dt = 1.0 / FPS
    steps = max(int(duration * FPS), 1)

    starts = []
    grip_starts = []
    for arm in arms:
        starts.append({n: arm.q_deg[n] for n in target_pose})
        grip_starts.append(arm.grip_val)

    print(f"{label} 중... ({duration:.1f}초)")
    for step in range(steps + 1):
        t = step / steps
        t_smooth = (1.0 - np.cos(t * np.pi)) / 2.0

        for i, arm in enumerate(arms):
            for joint_name, target_val in target_pose.items():
                start_val = starts[i][joint_name]
                arm.q_deg[joint_name] = start_val + (target_val - start_val) * t_smooth
            arm.grip_val = grip_starts[i] + (target_grip - grip_starts[i]) * t_smooth
            arm.send()

        print(f"\r  진행: {t*100:5.1f}%", end="", flush=True)
        time.sleep(dt)

    print(f"\r  {label} 완료!          ")


STARTUP_POSE = {
    "shoulder_pan":  STARTUP["shoulder_pan"],
    "shoulder_lift": STARTUP["shoulder_lift"],
    "elbow_flex":    STARTUP["elbow_flex"],
    "wrist_flex":    STARTUP["wrist_flex"],
}


def move_to_startup(arms):
    smooth_move(arms, STARTUP_POSE, STARTUP["gripper_init"], STARTUP["duration"], "시작 자세로 이동")
    for arm in arms:
        arm.init_target()


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    pygame.init()
    pygame.joystick.init()
    if pygame.joystick.get_count() == 0:
        print("게임패드가 감지되지 않습니다.")
        sys.exit(1)
    js = pygame.joystick.Joystick(0)
    js.init()
    print(f"게임패드: {js.get_name()}\n")

    right = connect_arm(CFG["robots"]["right_arm"], "오른팔")
    left  = connect_arm(CFG["robots"]["left_arm"],  "왼팔")

    # Smooth startup: move to vertical pose
    move_to_startup([right, left])

    for arm in [right, left]:
        p = arm.target_xyz
        print(f"  {arm.name} gripper tip: x={p[0]*100:+.1f}cm  z={p[2]*100:+.1f}cm")

    print(f"\n[조작법]")
    print("  === 오른팔 ===")
    print("  오른쪽 스틱 ↑↓    → 앞/뒤")
    print("  오른쪽 스틱 ←→    → shoulder_pan")
    print("  R1 / R2           → 위/아래")
    print("  Square / Circle   → wrist_roll 왼쪽/오른쪽")
    print("  Triangle / Cross  → gripper 열기/닫기")
    print("  === 왼팔 ===")
    print("  왼쪽 스틱 ↑↓      → 앞/뒤")
    print("  왼쪽 스틱 ←→      → shoulder_pan")
    print("  L1 / L2           → 위/아래")
    print("  D-pad ←→          → wrist_roll 왼쪽/오른쪽")
    print("  D-pad ↑↓          → gripper 열기/닫기")
    print("  Enter / Ctrl+C    → 시작 자세 복귀 후 종료\n")

    dt = 1.0 / FPS
    try:
        while True:
            t0 = time.perf_counter()
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    raise KeyboardInterrupt
                if event.type == pygame.KEYDOWN and event.key == pygame.K_RETURN:
                    raise KeyboardInterrupt

            # -- Right arm --
            right.update(
                stick_x=get_axis(js, GP["right_stick_x"]),
                stick_y=get_axis(js, GP["right_stick_y"]),
                btn_up=js.get_button(GP["r1"]),
                trigger_down=js.get_axis(GP["r2_trigger"]),
                stick_pressed=js.get_button(GP["r3"]),
            )
            if js.get_button(GP["square"]):
                right.apply_wrist_roll(+WRIST_ROLL_STEP)
            if js.get_button(GP["circle"]):
                right.apply_wrist_roll(-WRIST_ROLL_STEP)
            if js.get_button(GP["triangle"]):
                right.apply_gripper(+GRIPPER_STEP)
            if js.get_button(GP["cross"]):
                right.apply_gripper(-GRIPPER_STEP)

            # -- Left arm --
            left.update(
                stick_x=get_axis(js, GP["left_stick_x"]),
                stick_y=get_axis(js, GP["left_stick_y"]),
                btn_up=js.get_button(GP["l1"]),
                trigger_down=js.get_axis(GP["l2_trigger"]),
                stick_pressed=js.get_button(GP["l3"]),
            )
            dpad = js.get_hat(0)
            if dpad[0] < 0:
                left.apply_wrist_roll(+WRIST_ROLL_STEP)
            elif dpad[0] > 0:
                left.apply_wrist_roll(-WRIST_ROLL_STEP)
            if dpad[1] > 0:
                left.apply_gripper(+GRIPPER_STEP)
            elif dpad[1] < 0:
                left.apply_gripper(-GRIPPER_STEP)

            # -- Send --
            right.send()
            left.send()

            # -- Status --
            print(
                f"\r  R[{right.status_str()}]  L[{left.status_str()}]",
                end="", flush=True,
            )

            elapsed = time.perf_counter() - t0
            remaining = dt - elapsed
            if remaining > 0:
                time.sleep(remaining)

    except KeyboardInterrupt:
        pass

    # Return both arms to the fixed shutdown pose
    print()
    shutdown_pose = {
        "shoulder_pan":  SHUTDOWN["shoulder_pan"],
        "shoulder_lift": SHUTDOWN["shoulder_lift"],
        "elbow_flex":    SHUTDOWN["elbow_flex"],
        "wrist_flex":    SHUTDOWN["wrist_flex"],
        "wrist_roll":    SHUTDOWN["wrist_roll"],
    }
    smooth_move([right, left], shutdown_pose, SHUTDOWN["gripper"], SHUTDOWN["duration"], "종료 자세로 복귀")

    print("연결 해제 중...")
    right.robot.disconnect()
    left.robot.disconnect()
    pygame.quit()
    print("종료.")


if __name__ == "__main__":
    main()
