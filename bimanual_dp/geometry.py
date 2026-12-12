import torch
from torch.nn.functional import normalize

from .cooperative import conjugate, multiply, shortest


def encode_actions(target, anchor):
    """Encode each absolute target relative to the last observation in its arm's base."""
    target = target.unflatten(-1, (2, 8))
    anchor = anchor.unsqueeze(-2).unflatten(-1, (2, 8))
    q = shortest(
        multiply(normalize(target[..., 3:7], dim=-1), conjugate(normalize(anchor[..., 3:7], dim=-1)))
    )
    v = q[..., 1:]
    angle = 2 * torch.atan2(v.norm(dim=-1, keepdim=True), q[..., :1])
    rotation_vector = v * (2 / torch.sinc(angle / (2 * torch.pi)))
    return torch.cat(
        (target[..., :3] - anchor[..., :3], rotation_vector, target[..., 7:8]), -1
    ).flatten(-2)


def decode_actions(delta, anchor):
    delta = delta.unflatten(-1, (2, 7))
    anchor = anchor.unsqueeze(-2).unflatten(-1, (2, 8))
    v = delta[..., 3:6]
    half_angle = v.norm(dim=-1, keepdim=True) / 2
    q = torch.cat((half_angle.cos(), 0.5 * torch.sinc(half_angle / torch.pi) * v), -1)
    orientation = multiply(q, normalize(anchor[..., 3:7], dim=-1))
    return torch.cat((anchor[..., :3] + delta[..., :3], orientation, delta[..., 6:7]), -1).flatten(-2)
