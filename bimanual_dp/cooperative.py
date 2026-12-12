"""Batched rigid transforms. Poses use metres and unit quaternions in wxyz order."""

import torch
from torch.nn.functional import normalize


def conjugate(q):
    return torch.cat((q[..., :1], -q[..., 1:]), dim=-1)


def multiply(a, b):
    a, b = torch.broadcast_tensors(a, b)
    w, u = a[..., :1], a[..., 1:]
    s, v = b[..., :1], b[..., 1:]
    return torch.cat(
        (w * s - (u * v).sum(-1, keepdim=True), w * v + s * u + torch.cross(u, v, dim=-1)), dim=-1
    )


def rotate(q, v):
    u, v = torch.broadcast_tensors(q[..., 1:], v)
    uv = torch.cross(u, v, dim=-1)
    return v + 2 * (q[..., :1] * uv + torch.cross(u, uv, dim=-1))


def shortest(q):
    # At exactly pi either axis is valid. Resolve the tie independently of q's sign.
    dominant = q.gather(-1, q.abs().argmax(-1, keepdim=True))
    sign = torch.where(q[..., :1] == 0, dominant, q[..., :1])
    return torch.where(sign < 0, -q, q)


def dual_quaternion(position, rotation):
    rotation = shortest(rotation)
    translation = torch.cat((torch.zeros_like(position[..., :1]), position), -1)
    return torch.cat((rotation, 0.5 * multiply(translation, rotation)), -1)


def cooperative_features(state, wrench, base_poses, tool_mass, bias, gravity, force_frame):
    """Absolute and relative unit dual quaternions, plus world-frame force difference."""
    arms = state.unflatten(-1, (2, 8))
    base_q = normalize(base_poses[:, 3:], dim=-1)
    p = base_poses[:, :3] + rotate(base_q, arms[..., :3])
    q = multiply(base_q, normalize(arms[..., 3:7], dim=-1))
    pl, pr = p.unbind(-2)
    ql, qr = q.unbind(-2)
    relative_q = shortest(multiply(conjugate(ql), qr))
    identity = torch.zeros_like(relative_q)
    identity[..., 0] = 1
    # Square root in SE(3): h*h = rel implies (I + R_h) t_h = t_rel.
    # For a unit quaternion h, (I+R_h)^-1 = (I - [h.xyz/h.w]x)/2.
    half_q = normalize(identity + relative_q, dim=-1)
    relative_p = rotate(conjugate(ql), pr - pl)
    half_p = 0.5 * (relative_p - torch.cross(half_q[..., 1:] / half_q[..., :1], relative_p, dim=-1))
    absolute = dual_quaternion(pl + rotate(ql, half_p), multiply(ql, half_q))
    relative = dual_quaternion(relative_p, relative_q)
    force = wrench.unflatten(-1, (2, 6))[..., :3] - bias
    if force_frame == "tcp":
        force = rotate(q, force)
    elif force_frame == "base":
        force = rotate(base_q, force)
    force = force - tool_mass[:, None] * gravity
    left, right = force.unbind(-2)
    return absolute, relative, left - right
