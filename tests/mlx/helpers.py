"""Shared helpers for the torch-vs-MLX parity tests (added by Hongyi Hao, 2026).

The default check is a relative Frobenius error ``||mlx - torch|| / ||torch||
<= 1e-5`` per tensor; tests that need a looser bound say why next to it.
"""

from __future__ import annotations

import functools

import mlx.core as mx
import mujoco
import numpy as np
import torch
from mjlab.asset_zoo.robots.unitree_g1.g1_constants import G1_XML
from mjlab.tasks.tracking.mdp.commands import MotionLoader
from mjlab.utils.forward_kinematics import ForwardKinematics

from supermimic.representations import create_representation

RTOL = 1e-5
NUM_JOINTS = 29
G1_BODIES = (
  "pelvis",
  "left_hip_roll_link",
  "left_knee_link",
  "left_ankle_roll_link",
  "right_hip_roll_link",
  "right_knee_link",
  "right_ankle_roll_link",
  "torso_link",
  "left_shoulder_roll_link",
  "left_elbow_link",
  "left_wrist_yaw_link",
  "right_shoulder_roll_link",
  "right_elbow_link",
  "right_wrist_yaw_link",
)
ANCHOR_INDEX = G1_BODIES.index("torso_link")


def as_np(x) -> np.ndarray:
  if isinstance(x, torch.Tensor):
    return x.detach().cpu().double().numpy()
  return np.array(x.astype(mx.float32) if x.dtype == mx.bool_ else x).astype(np.float64)


def rel_err(got, want) -> float:
  got, want = as_np(got), as_np(want)
  assert got.shape == want.shape, (got.shape, want.shape)
  scale = np.linalg.norm(want)
  diff = np.linalg.norm(got - want)
  return float(diff / scale) if scale > 0 else float(diff)


def assert_close(got, want, rtol: float = RTOL, what: str = "") -> None:
  err = rel_err(got, want)
  assert err <= rtol, f"{what} relative error {err:.2e} > {rtol:.0e}"


def assert_tree_close(got: dict, want: dict, rtol: float = RTOL) -> None:
  assert set(got) == set(want), set(got) ^ set(want)
  worst = max((rel_err(got[k], want[k]), k) for k in want)
  assert worst[0] <= rtol, f"{worst[1]}: relative error {worst[0]:.2e} > {rtol:.0e}"


@functools.cache
def g1_fk() -> ForwardKinematics:
  """The G1 tracking task's forward kinematics (14 tracked bodies)."""
  model = mujoco.MjModel.from_xml_path(str(G1_XML))
  hinge = [
    j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
  ]
  names = [model.body(i).name for i in range(1, model.nbody)]
  rows = torch.tensor([names.index(n) for n in G1_BODIES])
  return ForwardKinematics(
    model,
    torch.arange(1, model.nbody),
    torch.tensor(model.jnt_qposadr[hinge]),
    rows,
  )


def random_quat(gen: torch.Generator, *shape: int) -> torch.Tensor:
  q = torch.randn(*shape, 4, generator=gen)
  return q / q.norm(dim=-1, keepdim=True)


def tilted_quat(gen: torch.Generator, *shape: int, tilt: float = 0.15):
  """Mostly upright root orientations with random yaw."""
  yaw = torch.rand(*shape, generator=gen) * 2 * torch.pi
  axis = torch.randn(*shape, 3, generator=gen) * tilt
  axis[..., 2] += 1.0
  axis = axis / axis.norm(dim=-1, keepdim=True)
  q = torch.cat(
    [torch.cos(yaw / 2)[..., None], torch.sin(yaw / 2)[..., None] * axis], -1
  )
  return q / q.norm(dim=-1, keepdim=True)


def random_full_state(gen: torch.Generator, *shape: int) -> torch.Tensor:
  """Plausible G1 gencoord full states."""
  n = NUM_JOINTS
  root_pos = torch.randn(*shape, 3, generator=gen) * 0.3
  root_pos[..., 2] += 0.8
  quat = tilted_quat(gen, *shape)
  qj = torch.randn(*shape, n, generator=gen) * 0.5
  lin = torch.randn(*shape, 3, generator=gen) * 0.7
  ang = torch.randn(*shape, 3, generator=gen) * 1.0
  vj = torch.randn(*shape, n, generator=gen) * 2.0
  return torch.cat([root_pos, quat, qj, lin, ang, vj], -1)


def make_motion(num_frames: int = 90, ends: tuple[int, ...] = (37, 90)):
  """A two-clip MotionLoader on the G1 skeleton, built without files."""
  gen = torch.Generator().manual_seed(7)
  motion = MotionLoader.__new__(MotionLoader)
  states = random_full_state(gen, num_frames)
  n = NUM_JOINTS
  motion.root_pos_w = states[:, :3].contiguous()
  motion.root_quat_w = states[:, 3:7].contiguous()
  motion.joint_pos = states[:, 7 : 7 + n].contiguous()
  motion.root_lin_vel_w = states[:, 7 + n : 10 + n].contiguous()
  motion.root_ang_vel_w = states[:, 10 + n : 13 + n].contiguous()
  motion.joint_vel = states[:, 13 + n :].contiguous()
  motion.fk = g1_fk()
  motion.fps = 50.0
  motion.time_step_total = num_frames
  motion.motion_ends = torch.tensor(ends, dtype=torch.long)
  motion.motion_names = [f"clip{i}" for i in range(len(ends))]
  return motion


def make_torch_representation(actor_obs_mode: str = "rep_state"):
  """A torch GenCoordRepresentation bound by hand (no env)."""
  gen = torch.Generator().manual_seed(3)
  default = torch.randn(NUM_JOINTS, generator=gen) * 0.2
  rep = create_representation(
    "gencoord",
    13 + 2 * NUM_JOINTS,
    NUM_JOINTS,
    dt=0.02,
    decimation=4,
    default_joint_pos=default,
    actor_obs_mode=actor_obs_mode,
  )
  lo = default - 1.0 - torch.rand(NUM_JOINTS, generator=gen)
  hi = default + 1.0 + torch.rand(NUM_JOINTS, generator=gen)
  rep._soft_joint_pos_limits = torch.stack([lo, hi], -1)
  rep.fk = g1_fk()
  return rep


def assert_as_accurate_as_torch(
  got, torch32, torch64, factor: float = 4.0, what: str = ""
) -> None:
  """For ill-conditioned quantities, where float32 rounding alone moves the
  result by more than ``RTOL`` (acos near +-1, long BPTT chains): MLX must be
  within ``RTOL`` of the float64 torch result, or no more than ``factor`` times
  as far from it as torch's own float32 result is."""
  ref = rel_err(torch32, torch64)
  err = rel_err(got, torch64)
  bound = max(RTOL, factor * ref)
  assert err <= bound, (
    f"{what} MLX error vs float64 {err:.2e} > {bound:.2e} "
    f"(torch float32 error {ref:.2e})"
  )
