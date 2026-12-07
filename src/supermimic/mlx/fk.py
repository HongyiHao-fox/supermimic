"""Forward kinematics on ``mlx.core``.

Added by Hongyi Hao, 2026. Runs mjlab's ``ForwardKinematics.__call__`` step for
step on the constants (``consts``, ``col``) of a built torch instance, so it
returns the same world-frame bodies and stays differentiable.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import mlx.core as mx

from supermimic.mlx.bridge import to_mx

if TYPE_CHECKING:
  from mjlab.utils.forward_kinematics import ForwardKinematics as TorchFK

Vec = tuple[mx.array, ...]


class ForwardKinematics:
  def __init__(self, fk: TorchFK):
    # (depth, R, 18) step constants and (depth, R) joint columns per path step.
    consts = to_mx(fk.consts)
    cols = to_mx(fk.col).astype(mx.int32)
    self.steps = [
      (cols[d], [consts[d, :, k] for k in range(18)]) for d in range(consts.shape[0])
    ]
    self.joint_names = list(fk.joint_names)

  def __call__(
    self,
    root_pos: mx.array,
    root_quat: mx.array,
    joint_pos: mx.array,
    root_lin_vel: mx.array,
    root_ang_vel: mx.array,
    joint_vel: mx.array,
  ) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    pad = [(0, 0)] * (joint_pos.ndim - 1) + [(0, 1)]
    joint_pos, joint_vel = mx.pad(joint_pos, pad), mx.pad(joint_vel, pad)
    zero, one = mx.array(0.0), mx.array(1.0)
    pos = lin = ang = (zero, zero, zero)
    quat = (one, zero, zero, zero)
    for col, c in self.steps:
      half = (mx.take(joint_pos, col, axis=-1) - c[17]) / 2
      anchor = _add(pos, _rotate(quat, tuple(c[:3])))
      qd = mx.take(joint_vel, col, axis=-1)
      twist = tuple(a * qd for a in _rotate(quat, tuple(c[3:6])))
      cos_h, sin_h = mx.cos(half), mx.sin(half)
      turn = tuple(
        cos_h * o + sin_h * t for o, t in zip(c[9:13], c[13:17], strict=True)
      )
      quat = _mul(quat, turn)
      pos = _add(anchor, _rotate(quat, tuple(c[6:9])))
      ang = _add(ang, twist)
      lin = _add(lin, _cross(anchor, twist))

    rq = root_quat[..., None, :]
    w, x, y, z = (rq[..., i] for i in range(4))
    norm = mx.sqrt(w * w + x * x + y * y + z * z)
    root = (w / norm, x / norm, y / norm, z / norm)

    def split(v: mx.array) -> Vec:
      v = v[..., None, :]
      return (v[..., 0], v[..., 1], v[..., 2])

    pos = _rotate(root, pos)
    ang = _add(split(root_ang_vel), _rotate(root, ang))
    lin = _add(split(root_lin_vel), _rotate(root, lin))
    lin = _add(lin, _cross(ang, pos))
    pos = _add(split(root_pos), pos)
    quat_w = _mul(root, quat)
    return (
      mx.stack(pos, -1),
      mx.stack(quat_w, -1),
      mx.stack(lin, -1),
      mx.stack(ang, -1),
    )


def _add(a: Vec, b: Vec) -> Vec:
  return tuple(x + y for x, y in zip(a, b, strict=True))


def _cross(a: Vec, b: Vec) -> Vec:
  return (
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  )


def _rotate(q: Vec, v: Vec) -> Vec:
  t = tuple(2 * x for x in _cross(q[1:], v))
  return _add(_add(v, tuple(q[0] * x for x in t)), _cross(q[1:], t))


def _mul(a: Vec, b: Vec) -> Vec:
  aw, ax, ay, az = a
  bw, bx, by, bz = b
  return (
    aw * bw - ax * bx - ay * by - az * bz,
    aw * bx + ax * bw + ay * bz - az * by,
    aw * by - ax * bz + ay * bw + az * bx,
    aw * bz + ax * by - ay * bx + az * bw,
  )
