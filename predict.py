"""Offline sampling from a recorded observation window."""

import argparse
from pathlib import Path

import numpy as np
import torch

from bimanual_dp.dataset import Episodes
from bimanual_dp.policy import BimanualDP, Config


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--index", type=int, default=0, help="window index in the dataset")
    p.add_argument("--output", type=Path, required=True, help="absolute dual-arm targets (.npy)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if saved.get("backend") != "dual-lift-paper-v1" and not (
        saved.get("backend") == "lerobot-v0.4.4" and saved["config"].get("variant") == "dp"
    ):
        raise ValueError(
            "Incompatible encoder version. Use a checkpoint from this paper implementation."
        )
    config = Config(**saved["config"])
    model = BimanualDP(config)
    model.load_state_dict(saved["model"])
    model.to(args.device).eval()
    obs, _ = Episodes(args.data, config)[args.index]
    actions = model.predict_action({k: v.unsqueeze(0).to(args.device) for k, v in obs.items()})
    output = actions[0].cpu().numpy()
    if not np.isfinite(output).all():
        raise ValueError("Non-finite sampled actions")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, output)
    print(f"Saved {output.shape} absolute targets")


if __name__ == "__main__":
    main()
