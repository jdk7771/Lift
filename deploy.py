"""Run Dual Lift policies with the hardware environment used by flexiv-policy-runner."""

import argparse
from contextlib import ExitStack
import json
import importlib.util
from multiprocessing import Pipe
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
ARMS = ("left", "right")


def load_dual_lift_config(path):
    spec = importlib.util.spec_from_file_location("dual_lift_deploy_config", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load dual_lift config: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def observations(images, states, cameras, variant):
    # The dataset converter stores 256-square RGB PNGs before training resizes to 128.
    rgb = {name: Image.fromarray(images["color_" + name]).resize(
        (256, 256), Image.Resampling.BICUBIC).tobytes() for name in cameras}
    keys = ["tcp_pose", "ee_state"]
    if variant == "bimanual":
        keys.append("ext_wrench_in_tcp")
    arms = {side: {key: np.asarray(states[side][key]).tolist() for key in keys} for side in ARMS}
    return rgb, arms


def send_action(agent, action, previous):
    for side, row in zip(ARMS, np.asarray(action).reshape(2, 8)):
        arm = agent.arms[side]
        arm.send_tcp_pose(arm.pose_from_robot_world(row[:7]))
        opened = row[7] >= arm.gripper_threshold_m
        if previous.get(side) != opened:
            arm.send_ee_command(row[7:])
            previous[side] = opened


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/deployment_flexiv.json")
    parser.add_argument("--checkpoint", help="override the configured TCP checkpoint")
    parser.add_argument("--check", action="store_true", help="test inference and hardware imports offline")
    parser.add_argument("--once", action="store_true", help="send one action to both robots")
    args = parser.parse_args()
    settings = json.loads(args.config.read_text())
    runner = settings["flexiv_runner"]
    root = (ROOT / runner["root"]).resolve()
    interface_root = os.environ.get("FLEXIV_INTERFACE_ROOT", settings["interface_root"])
    sys.path[:0] = [str(root), interface_root]
    from easydict import EasyDict
    from modules.flexiv_agent import FlexivAgent
    from utils.task_config import load_task_config
    from deployment.gohome import run as run_gohome
    from flexiv_robot_interface import flexiv_rizon_interface as single

    cfg = EasyDict(load_task_config(root / runner["task_config"]))
    checkpoint = ROOT / (args.checkpoint or settings["checkpoint"])
    period = 1.0 / settings["frequency_hz"]
    with ExitStack() as stack:
        channel, child = Pipe()
        with child:
            process = subprocess.Popen([
                os.environ.get("POLICY_PYTHON", str(ROOT / ".venv/bin/python")),
                "-m", "deployment.runtime", str(child.fileno()), str(checkpoint), settings["device"],
            ], cwd=ROOT, pass_fds=(child.fileno(),))
        stack.callback(process.wait)
        stack.callback(channel.close)
        cameras, variant = channel.recv()
        cfg.hardware.cameras = {name: cfg.hardware.cameras[name] for name in cameras}
        print({side: cfg.hardware.arms[side].serial for side in ARMS},
              {name: cfg.hardware.cameras[name].serial for name in cameras}, flush=True)
        if args.check:
            states = {side: dict(tcp_pose=[0, 0, 0, 1, 0, 0, 0], ee_state=[0.03],
                                 ext_wrench_in_tcp=[0] * 6) for side in ARMS}
            images = {"color_" + name: np.zeros((720, 1280, 3), np.uint8) for name in cameras}
            channel.send(observations(images, states, cameras, variant))
            print(f"{checkpoint.name}: offline TCP action {np.asarray(channel.recv()).shape}")
            return

        agent = FlexivAgent(cfg)
        stack.callback(agent.stop)
        dual_lift_config = load_dual_lift_config(settings["dual_lift_config"])
        run_gohome(agent, dual_lift_config, single)
        agent.apply_cartesian_limits(cfg.ready_pose, cfg.control_mode)
        previous = {}
        while True:
            started = time.monotonic()
            channel.send(observations(agent.get_observations(), agent.get_full_states(), cameras, variant))
            send_action(agent, channel.recv(), previous)
            if args.once:
                break
            time.sleep(max(0, period - (time.monotonic() - started)))


if __name__ == "__main__":
    main()
