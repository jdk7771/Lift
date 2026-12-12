"""Section III-C/D: modality tokens and geometry-guided fusion."""

import torch
from lerobot.policies.diffusion.modeling_diffusion import _replace_submodules
from lerobot.policies.utils import get_output_shape
from torch import nn
from torchvision.models import resnet18
from torchvision.transforms import CenterCrop, RandomCrop

from .cooperative import cooperative_features


class ObservationEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg.width
        if d <= 0 or d % 4 or cfg.force_scale <= 0 or cfg.history <= 0:
            raise ValueError(
                "width must be a positive multiple of four, and force_scale/history positive"
            )
        self.cfg = cfg
        # Shared across all cameras and times. Replace BatchNorm with GroupNorm for EMA stability.
        resnet = nn.Sequential(*list(resnet18(weights=None).children())[:-2])
        resnet = _replace_submodules(
            root_module=resnet,
            predicate=lambda m: isinstance(m, nn.BatchNorm2d),
            func=lambda m: nn.GroupNorm(
                num_groups=m.num_features // 16, num_channels=m.num_features
            ),
        )
        self.backbone = nn.Sequential(resnet, nn.Conv2d(512, d, 1))
        img_hw = cfg.crop_size or cfg.image_size
        _, _, feat_h, feat_w = get_output_shape(self.backbone, (1, 3, img_hw, img_hw))
        self.spatial_pos = nn.Parameter(torch.randn(feat_h * feat_w, d) * 0.02)
        self.view_time = nn.Parameter(torch.randn(cfg.history, len(cfg.cameras), d) * 0.02)
        self.force_conv = nn.Sequential(
            nn.Conv1d(3, d, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(d, d, kernel_size=3, padding=1),
        )
        self.force_time = nn.Parameter(torch.randn(cfg.history, d) * 0.02)
        self.absolute_conv = nn.Sequential(
            nn.Conv1d(8, d, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(d, d, kernel_size=cfg.history),
        )
        self.relative_conv = nn.Sequential(
            nn.Conv1d(8, d, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(d, d, kernel_size=cfg.history),
        )
        self.norm_visual = nn.LayerNorm(d)
        self.norm_force = nn.LayerNorm(d)
        self.norm_structure = nn.LayerNorm(d)
        self.vision_from_force = nn.MultiheadAttention(d, 4, batch_first=True)
        self.force_from_vision = nn.MultiheadAttention(d, 4, batch_first=True)
        self.norm_vision_align = nn.LayerNorm(d)
        self.norm_force_align = nn.LayerNorm(d)
        self.structure_from_vision = nn.MultiheadAttention(d, 4, batch_first=True)
        self.structure_from_force = nn.MultiheadAttention(d, 4, batch_first=True)
        self.fuse = nn.Linear(2 * d, d)
        self.norm_out = nn.LayerNorm(d)
        for key, shape in [
            ("base_poses", (2, 7)),
            ("force_bias", (2, 3)),
            ("tool_mass", (2,)),
            ("gravity", (3,)),
        ]:
            val = torch.as_tensor(getattr(cfg, key), dtype=torch.float32)
            if val.shape != shape or not val.isfinite().all():
                raise ValueError(f"Invalid calibration: {key}")
            self.register_buffer(key, val)
        if (self.base_poses[:, 3:].norm(dim=-1) < 1e-6).any() or cfg.force_frame not in (
            "world",
            "base",
            "tcp",
        ):
            raise ValueError("Invalid base quaternion or force frame")

    def forward(self, images, state, wrench):
        b, t, n = images.shape[:3]
        if t != self.cfg.history or n != len(self.cfg.cameras):
            raise ValueError(
                f"Expected history={self.cfg.history} and cameras={len(self.cfg.cameras)}; "
                f"got t={t}, n={n}"
            )
        pixels = images.flatten(0, 2)
        if self.cfg.crop_size:
            crop = RandomCrop if self.training else CenterCrop
            pixels = crop(self.cfg.crop_size)(pixels)
        features = self.backbone(pixels).flatten(2).transpose(1, 2)
        visual = (
            features.reshape(b, t, n, -1, self.cfg.width)
            + self.view_time[None, :, :, None, :]
            + self.spatial_pos[None, None, None, :, :]
        )
        visual = self.norm_visual(visual.flatten(1, 3))
        absolute, relative, force = cooperative_features(
            state,
            wrench,
            self.base_poses,
            self.tool_mass,
            self.force_bias,
            self.gravity,
            self.cfg.force_frame,
        )
        force = self.force_conv(force.transpose(1, 2) / self.cfg.force_scale).transpose(1, 2)
        force = self.norm_force(force + self.force_time)
        structure = self.norm_structure(
            torch.stack(
                (
                    self.absolute_conv(absolute.transpose(1, 2)).squeeze(-1),
                    self.relative_conv(relative.transpose(1, 2)).squeeze(-1),
                ),
                dim=1,
            )
        )
        v = self.norm_vision_align(
            visual + self.vision_from_force(visual, force, force, need_weights=False)[0]
        )
        f = self.norm_force_align(
            force + self.force_from_vision(force, visual, visual, need_weights=False)[0]
        )
        sv = self.structure_from_vision(structure, v, v, need_weights=False)[0]
        sf = self.structure_from_force(structure, f, f, need_weights=False)[0]
        return self.norm_out(structure + self.fuse(torch.cat((sv, sf), -1))).flatten(1)
