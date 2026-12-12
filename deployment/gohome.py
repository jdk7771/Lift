"""Dual Lift go-home sequence shared by real-robot deployment."""

from __future__ import annotations

import time
from typing import Mapping


def _gripper_command(config: Mapping, serial: str, key: str):
    """Read a switch command from dual_lift.py's teleop_group."""
    for group in config.teleop_group:
        if group["follower_robot"] == serial:
            return group["gripper_switch_command"][key]["command"]
    raise KeyError(f"No dual_lift gripper command for {serial}")


def _wait_gripper_target(agent, side, target_width, timeout=3.0):
    """Match dual_lift.py's non-fatal open-gripper wait."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = agent.arms[side].gripper.gripper.states()
        if not state.is_moving and abs(float(state.width) - target_width) <= 0.005:
            return True
        time.sleep(0.05)
    state = agent.arms[side].gripper.gripper.states()
    print(
        f"[GoHome] warning: {side} gripper target={target_width:.3f} m, "
        f"current={float(state.width):.3f} m, moving={state.is_moving}",
        flush=True,
    )
    return False


def run(agent, config, single, *, sides=("left", "right")):
    """Close grippers first, then home and zero the configured follower arms.

    ``config`` is the module at
    ``data_collector_web-v0.4.9-x86_64/configs/dual_lift.py``.  The active
    runner agent owns only the two follower arms used by policy deployment.
    """
    selected = tuple(sides)
    if set(selected) != set(agent.arms):
        raise ValueError(f"Deployment arms {tuple(agent.arms)} do not match gohome {selected}")

    serials = {side: agent.arms[side].serial for side in selected}
    for side in selected:
        command = _gripper_command(config, serials[side], "start_state")
        values = (command["width"], command["speed"], command["max_force"])
        print(f"[GoHome] close {side} before homing: {values}", flush=True)
        agent.arms[side].gripper.gripper.Move(*values)
    for side in selected:
        agent._wait_gripper_stopped(side)
        width = agent.arms[side].gripper.gripper.states().width
        print(f"[GoHome] {side} gripper settled at width={float(width):.4f} m", flush=True)

    for side in selected:
        serial = serials[side]
        if serial not in config.HOME_POSES_DEG:
            raise KeyError(f"No HOME_POSES_DEG entry for {serial}")
        print(f"[GoHome] move {side} ({serial})", flush=True)
        single.move_j_deg(
            agent.arms[side].robot.robot,
            config.HOME_POSES_DEG[serial],
            max_vel=1,
            max_acc=1,
            is_lock_ext_axis=False,
            compliant=True,
            is_blocking=False,
        )
    for side in selected:
        serial = serials[side]
        single.wait_for_joint_reached_or_timeout(
            agent.arms[side].robot.robot,
            config.HOME_POSES_DEG[serial],
            5,
            10,
            is_check_ext_axis=False,
        )

    for side in selected:
        robot = agent.arms[side].robot.robot
        single.zero_ft_sensor(robot)
        single.reset_cartesian_impedance(robot)

    for side in selected:
        command = _gripper_command(config, serials[side], "open")
        values = (command["width"], command["speed"], command["max_force"])
        print(f"[GoHome] open {side} before policy: {values}", flush=True)
        agent.arms[side].gripper.gripper.Move(*values)
    for side in selected:
        command = _gripper_command(config, serials[side], "open")
        _wait_gripper_target(agent, side, command["width"])

    print("[GoHome] dual_lift home complete, grippers open", flush=True)
