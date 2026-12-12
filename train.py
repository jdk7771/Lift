import argparse
import json
import tempfile
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import torch
from diffusers.optimization import get_cosine_schedule_with_warmup
from torch.utils.data import DataLoader

from bimanual_dp.dataset import Episodes
from bimanual_dp.policy import BimanualDP, Config


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--experiment", help="named preset in a shared config")
    p.add_argument(
        "--check", action="store_true", help="read data and run forward/inference without optimization"
    )
    p.add_argument("--policy", choices=["dp", "bimanual"], help="default: bimanual")
    p.add_argument("--data", type=Path)
    p.add_argument("--config", type=Path, help="JSON overrides for policy.Config")
    p.add_argument("--output", type=Path)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args()
    settings = json.loads(args.config.read_text()) if args.config else {}
    training = {
        "steps": 10000,
        "batch_size": 32,
        "workers": 2,
        "seed": 42,
        "lr": 1e-4,
        "warmup_steps": 500,
        "grad_clip": 1.0,
        "ema_decay": 0.999,
    }
    if "experiments" in settings:
        if args.experiment not in settings["experiments"]:
            p.error("Choose --experiment from " + ", ".join(settings["experiments"]))
        config = Config(**(settings["model"] | settings["experiments"][args.experiment]))
        training.update(settings["training"])
        args.data = args.data or Path(settings["data"])
        args.output = args.output or Path(settings["output_dir"]) / (args.experiment + ".pt")
    else:
        if args.experiment or not args.data or not args.output:
            p.error("Supply a shared config and experiment, or --data and --output")
        config = Config(**settings)
    for key in ("steps", "batch_size", "workers", "seed"):
        if getattr(args, key) is None:
            setattr(args, key, training[key])
    if args.steps <= 0 or args.batch_size <= 0 or args.workers < 0:
        p.error("Invalid steps, batch size or workers")
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    if args.policy:
        config.variant = args.policy
    model = BimanualDP(config).to(args.device)
    data = Episodes(args.data, config)
    mean, std = data.action_stats()
    model.action_mean.copy_(mean)
    model.action_std.copy_(std)
    loader = DataLoader(
        data,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        persistent_workers=args.workers > 0,
        generator=torch.Generator().manual_seed(args.seed),
    )
    if args.check:
        model.eval()
        from torch.utils.data import default_collate

        obs, target = default_collate([data[0]])
        obs = {k: v.to(args.device) for k, v in obs.items()}
        with torch.inference_mode():
            loss = model(obs, target.to(args.device))
            pred = model.predict_action(obs)
        assert loss.isfinite() and pred.isfinite().all()
        print(
            f"{len(data)} windows, {config.variant}/{config.target_source}, prediction {tuple(pred.shape)}"
        )
        return
    optimizer = torch.optim.AdamW(model.parameters(), lr=training["lr"])
    schedule = get_cosine_schedule_with_warmup(
        optimizer, min(training["warmup_steps"], args.steps - 1), args.steps
    )
    ema = deepcopy(model).eval().requires_grad_(False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    step = 0
    while step < args.steps:
        for obs, action in loader:
            obs = {k: v.to(args.device) for k, v in obs.items()}
            optimizer.zero_grad(set_to_none=True)
            loss = model(obs, action.to(args.device))
            if not loss.isfinite():
                raise ValueError(f"Non-finite loss at step {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), training["grad_clip"], error_if_nonfinite=True
            )
            optimizer.step()
            schedule.step()
            with torch.no_grad():
                decay = min(training["ema_decay"], (1 + step) / (10 + step))
                for avg, current in zip(ema.parameters(), model.parameters(), strict=True):
                    avg.lerp_(current, 1 - decay)
                for avg, current in zip(ema.buffers(), model.buffers(), strict=True):
                    avg.copy_(current)
            step += 1
            if step == 1 or step % 100 == 0 or step == args.steps:
                print(f"step={step} loss={loss.item():.5f}", flush=True)
            if step % 1000 == 0 or step == args.steps:
                with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
                    path = Path(tmp) / "checkpoint.pt"
                    torch.save(
                        {
                            "backend": "dual-lift-paper-v1",
                            "config": asdict(config),
                            "model": ema.state_dict(),
                            "step": step,
                        },
                        path,
                    )
                    path.replace(args.output)
            if step == args.steps:
                break


if __name__ == "__main__":
    main()
