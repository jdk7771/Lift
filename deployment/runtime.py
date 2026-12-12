"""Checkpoint inference in the project's LeRobot environment."""

from multiprocessing.connection import Connection
from pathlib import Path

import cv2
import numpy as np
import torch

from bimanual_dp.policy import BimanualDP, Config


class BimanualDeployment:
    def __init__(self, checkpoint, device):
        saved = torch.load(Path(checkpoint), map_location="cpu", weights_only=True)
        self.config = Config(**saved["config"])
        if self.config.action_space != "tcp":
            raise ValueError("Flexiv deployment requires a TCP checkpoint")
        self.device = torch.device(device)
        self.model = BimanualDP(self.config).to(self.device).eval()
        self.model.load_state_dict(saved["model"], strict=True)
        self.model.reset()
        self.cameras = [key.split(".")[-1] for key in self.config.cameras]

    @torch.inference_mode()
    def step(self, images, arms):
        size = self.config.image_size
        pixels = [cv2.resize(images[name], (size, size), interpolation=cv2.INTER_AREA)
                  for name in self.cameras]
        state = []
        for side in ("left", "right"):
            pose = np.asarray(arms[side]["tcp_pose"], dtype=np.float32).reshape(7).copy()
            # Dataset axis-angle conversion uses the shortest rotation.
            if pose[3] < 0:
                pose[3:] *= -1
            state.extend([*pose, arms[side]["ee_state"][0]])
        batch = {
            "images": torch.as_tensor(np.stack(pixels), device=self.device).permute(0, 3, 1, 2)[None],
            "state": torch.tensor([state], device=self.device, dtype=torch.float32),
        }
        if self.config.variant == "bimanual":
            wrench = [arms[side]["ext_wrench_in_tcp"] for side in ("left", "right")]
            batch["force"] = torch.tensor(wrench, dtype=torch.float32, device=self.device).reshape(1, 12)
        if any(not value.isfinite().all() for key, value in batch.items() if key != "images"):
            raise ValueError("Nonfinite robot feedback")
        action = self.model.select_action(batch)[0].cpu().numpy()
        if not np.isfinite(action).all():
            raise ValueError("Nonfinite TCP prediction")
        return action


def serve(fd, checkpoint, device):
    with Connection(fd) as channel:
        runtime = BimanualDeployment(checkpoint, device)
        channel.send((runtime.cameras, runtime.config.variant))
        while True:
            try:
                images, arms = channel.recv()
            except EOFError:
                return
            frames = {name: np.frombuffer(rgb, np.uint8).reshape(256, 256, 3)
                      for name, rgb in images.items()}
            channel.send(runtime.step(frames, arms).tolist())


if __name__ == "__main__":
    import sys

    serve(int(sys.argv[1]), sys.argv[2], sys.argv[3])
