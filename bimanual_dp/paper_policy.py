from collections import deque

from lerobot.policies.diffusion.modeling_diffusion import (
    DiffusionConditionalUnet1d,
    DiffusionModel,
    DiffusionPolicy,
    _make_noise_scheduler,
)
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.utils.constants import OBS_IMAGES, OBS_STATE
from torch import nn

from .encoder import ObservationEncoder


class PaperModel(DiffusionModel):
    """Use LeRobot's diffusion loss/sampler with the Eq. 9 global condition."""

    def __init__(self, config, settings):
        nn.Module.__init__(self)
        self.config = config
        self.encoder = ObservationEncoder(settings)
        self.unet = DiffusionConditionalUnet1d(config, global_cond_dim=2 * settings.width)
        self.noise_scheduler = _make_noise_scheduler(
            config.noise_scheduler_type,
            num_train_timesteps=config.num_train_timesteps,
            beta_start=config.beta_start,
            beta_end=config.beta_end,
            beta_schedule=config.beta_schedule,
            clip_sample=config.clip_sample,
            clip_sample_range=config.clip_sample_range,
            prediction_type=config.prediction_type,
        )
        self.num_inference_steps = config.num_inference_steps or config.num_train_timesteps

    def generate_actions(self, batch, noise=None):
        assert batch[OBS_STATE].shape[1] == self.config.n_obs_steps
        cond = self._prepare_global_conditioning(batch)
        chunk = self.conditional_sample(len(cond), global_cond=cond, noise=noise)
        return chunk[:, : self.config.n_action_steps]

    def _prepare_global_conditioning(self, batch):
        if "observation.force" not in batch:
            raise ValueError("PaperModel requires synchronized left and right wrist wrench")
        return self.encoder(batch[OBS_IMAGES], batch[OBS_STATE], batch["observation.force"])


class PaperPolicy(DiffusionPolicy):
    def __init__(self, config, settings):
        PreTrainedPolicy.__init__(self, config)
        config.validate_features()
        self.diffusion = PaperModel(config, settings)
        self.reset()

    def reset(self):
        super().reset()
        self._queues["observation.force"] = deque(maxlen=self.config.n_obs_steps)
