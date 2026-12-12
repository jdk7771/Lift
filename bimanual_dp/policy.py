"""Adapter from the Transfer dataset to the local LeRobot DiffusionPolicy."""

from dataclasses import dataclass

import torch
from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE
from torch import nn

from .geometry import decode_actions, encode_actions
from .paper_policy import PaperPolicy


@dataclass
class Config:
    width: int = 96
    base_poses: tuple = ((0, 0, 0, 1, 0, 0, 0), (0, 0, 0, 1, 0, 0, 0))
    tool_mass: tuple = (0.0, 0.0)
    force_bias: tuple = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    gravity: tuple = (0.0, 0.0, -9.80665)
    force_frame: str = "tcp"
    force_scale: float = 10.0
    crop_size: int = 0
    down_dims: tuple = (64, 128, 256)
    target_source: str = "command"
    action_space: str = "tcp"
    signals: str = "aligned/dual_lift_15hz.npz"

    @property
    def target_offset(self):
        return self.history - 1 if self.variant == "bimanual" else 0

    cameras: tuple = (
        "observation.images.image",
        "observation.images.image2",
        "observation.images.image3",
    )
    history: int = 2
    horizon: int = 16
    image_size: int = 96
    variant: str = "bimanual"
    n_action_steps: int = 8


class BimanualDP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        if config.variant not in ("dp", "bimanual"):
            raise ValueError("variant must be dp or bimanual")
        if not 1 <= config.n_action_steps <= config.horizon - config.history + 1:
            raise ValueError("execution chunk does not fit inside prediction horizon")
        inputs = {OBS_STATE: PolicyFeature(FeatureType.STATE, (16,))}
        inputs.update(
            {
                key: PolicyFeature(FeatureType.VISUAL, (3, config.image_size, config.image_size))
                for key in config.cameras
            }
        )
        if config.target_source not in ("command", "state") or config.action_space not in (
            "joint",
            "tcp",
        ):
            raise ValueError("Expected command/state and joint/tcp")
        if not 0 <= config.crop_size <= config.image_size:
            raise ValueError("Invalid crop size")
        if config.variant == "bimanual":
            inputs["observation.force"] = PolicyFeature(FeatureType.STATE, (12,))
        dp_config = DiffusionConfig(
            input_features=inputs,
            output_features={ACTION: PolicyFeature(FeatureType.ACTION, (14,))},
            crop_shape=(config.crop_size,) * 2 if config.crop_size else None,
            horizon=config.horizon,
            n_obs_steps=config.history,
            n_action_steps=config.n_action_steps,
            down_dims=tuple(config.down_dims),
            noise_scheduler_type="DDIM",
            num_inference_steps=20,
            clip_sample=False,
            normalization_mapping={
                "STATE": NormalizationMode.IDENTITY,
                "VISUAL": NormalizationMode.IDENTITY,
                "ACTION": NormalizationMode.IDENTITY,
            },
        )
        self.policy = (
            PaperPolicy(dp_config, config)
            if config.variant == "bimanual"
            else DiffusionPolicy(dp_config)
        )
        self.register_buffer("action_mean", torch.zeros(14))
        self.register_buffer("action_std", torch.ones(14))

    def _batch(self, obs):
        cameras = obs["images"].float().div(255).unbind(-4)
        batch = dict(zip(self.config.cameras, cameras, strict=True))
        batch[OBS_STATE] = obs["state"]
        if self.config.variant == "bimanual":
            batch["observation.force"] = obs["force"]
        return batch

    def forward(self, obs, action):
        batch = self._batch(obs)
        delta = (
            action
            if self.config.action_space == "joint"
            else encode_actions(action, obs["state"][:, -1])
        )
        batch[ACTION] = (delta - self.action_mean) / self.action_std
        batch["action_is_pad"] = torch.zeros(delta.shape[:2], dtype=torch.bool, device=delta.device)
        loss, _ = self.policy(batch)
        return loss

    @torch.inference_mode()
    def predict_action(self, obs):
        batch = self._batch(obs)
        batch[OBS_IMAGES] = torch.stack([batch[k] for k in self.config.cameras], dim=-4)
        delta = self.policy.diffusion.generate_actions(batch)
        return self._decode(delta, obs["state"][:, -1])

    def _decode(self, delta, anchor):
        target = delta * self.action_std + self.action_mean
        return target if self.config.action_space == "joint" else decode_actions(target, anchor)

    def reset(self):
        self.policy.reset()
        self._chunk_anchor = None

    @torch.inference_mode()
    def select_action(self, obs):
        # All queued deltas refer to the pose at the start of that chunk.
        if not self.policy._queues[ACTION]:
            self._chunk_anchor = obs["state"].clone()
        delta = self.policy.select_action(self._batch(obs))
        return self._decode(delta.unsqueeze(1), self._chunk_anchor).squeeze(1)
