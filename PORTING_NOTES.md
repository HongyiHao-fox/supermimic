# Porting notes: SuperMimic on Apple Silicon (PyTorch CPU/MPS → MLX)

Running log of the macOS port. Newest stage last.

## Environment

| Item | Value |
|---|---|
| Machine | Apple M5 Pro, 18 cores, 48 GB unified memory, macOS (Darwin 27.2) |
| Python | 3.13.18 (conda env `supermimic`) |
| torch | 2.15.0 (MPS available); `torch.get_num_threads()` = 6 |
| mjlab | 1.6.0 (editable, `../mjlab_research`, unmodified) |
| mujoco / mujoco-warp / warp-lang | 4.0.1 / 4.0.1 / 1.20.0 |
| rsl-rl-lib / tensordict / tyro | 5.5.2 / 0.15.6 / 1.0.17 |
| mlx | not installed yet (Stage 2) |

Env setup done in this port: `pip install "pytest>=9.0.2"` (it is in the repo's `dev`
dependency group but was missing from the conda env).

## Stage 0: original code on CPU

**Result: runs on macOS CPU with no source changes.** `torch.compile` (Inductor CPU
backend), fused/capturable Adam and `torch.optim.Muon` all work on CPU in torch 2.15.
`CapturedUpdate` already falls back to eager off CUDA, and bf16 autocast is already
gated on `is_cuda`.

### CLI note: tuple flags use Python syntax

mjlab's `TYRO_FLAGS` includes `UsePythonSyntaxForLiteralCollections`, so tuple flags
take **one** Python-literal token. `--runner.dynamics-hidden-dims 512 512` fails with
`Unrecognized options: 512, 256`; write `"(512, 512)"` instead. The working command:

```bash
WANDB_MODE=offline python src/supermimic/scripts/train.py SuperMimic-GenCoord-G1 \
  --device cpu --num-envs 32 \
  --motion-file ~/Desktop/Projects/motions/npz/run1_subject5.npz \
  --runner.dynamics-hidden-dims "(512, 512)" --runner.actor-hidden-dims "(512, 256)" \
  --runner.wm.batch-size 256 --runner.wm.num-batches 2 \
  --runner.policy.batch-size 256 --runner.policy.horizon 16 \
  --runner.replay-ratio 4 --runner.max-iterations 50 \
  --runner.run-name mac_cpu_smoke
```

### Smoke run (the command above)

Exit 0, 50 iterations, 42.4 s wall for the whole process (including startup).
WM loss and policy reward are logged.

| Log window (10 iters) | Collection | WM learn | Policy learn |
|---|---|---|---|
| 0 | 5.47 s (first steps: Warp kernel load, env warm-up) | – | – |
| 1 | 0.42 s | – | – |
| 2 | 0.15 s | – | – |
| 3 | 0.15 s | – | – |
| 4 | 0.15 s | 14.44 s | 4.88 s |

Final logged values: `Loss/state` 6.29, `Policy/reward` −0.29, `Policy/value_function`
0.061, mean episode length 24.3.

**Caveat: this config trains only once in 50 iterations.** The runner's train ratio is
`num_envs / wm.num_batches / wm.batch_size / wm.horizon * replay_ratio`
= 32 / 2 / 256 / 8 × 4 = 1/32, so there is one WM + policy update every 32 sim steps
(here at step 32). That one update's 14.4 s + 4.9 s is mostly a **cold
`torch.compile`** (later runs reuse Inductor's on-disk cache). So this run measures
compile cost, not per-update training cost.

### Steady-state timing run (`--runner.replay-ratio 128`, otherwise identical)

Ratio = 1, so about one update per sim step. Exit 0, 108 s wall.

| Log window | Collection | WM learn | Policy learn | `Loss/state` | `Policy/reward` |
|---|---|---|---|---|---|
| 1 (first updates) | 0.39 s | 6.48 s | 3.67 s | 7.61 | −0.55 |
| 2 | 0.16 s | 14.74 s | 8.47 s | 2.63 | 0.11 |
| 3 | 0.16 s | 14.88 s | 8.51 s | 1.55 | 0.32 |
| 4 | 0.16 s | 14.97 s | 8.53 s | 1.23 | 0.50 |

Steady state on CPU (32 envs, the small MLPs):

- **Collection: ≈ 16 ms per sim iteration**
- **WM update: ≈ 1.49 s** (2 batches × 256 × horizon 8)
- **Policy update: ≈ 0.85 s** (BPTT horizon 16, batch 256, plus the critic fit)
- Amortized in the smoke config (1 update / 32 iters): ≈ 16 ms + 2.34 s / 32 ≈ **89 ms/iter**,
  of which about 82% is training.

WM loss falls and imagined reward rises across windows, so the learning loop works.

### Where CPU training time goes (cProfile, 30 iters, replay-ratio 128)

| Function | Cumulative |
|---|---|
| `_optimize_step` (all learners) | 47.5 s |
| ↳ `torch.optim.Muon.step` | 42.4 s |
| ↳ `_zeropower_via_newtonschulz` (552 calls, 75 ms each) | 41.5 s |
| `torch.addmm` (tottime, almost all inside Newton–Schulz) | 41.9 s |
| `_fit_critic` | 4.7 s |
| autograd backward | 4.8 s |

**Muon accounts for about 80% of CPU training time.** `torch.optim.Muon` always
casts the gradient to **bfloat16** for Newton–Schulz (`grad.to(dtype=torch.bfloat16)`).
On this CPU a bf16 512³ `addmm` takes 1.16 ms against 0.24 ms in fp32 (isolated
microbenchmark), and it is slower again inside the training loop. Not changed in
Stage 0 because it is a speed problem, not a blocker.

This also matters later:
- Stage 1 (MPS): bf16 matmul runs natively on the GPU, so this cost should mostly go away.
- Stage 2 (MLX parity): torch's Muon update is only bf16-accurate, so the MLX
  optimizer-step parity test cannot hit 1e-5 against `torch.optim.Muon` as is. It
  needs either an fp32 reference Newton–Schulz or a bf16-level tolerance with a
  written justification.

### Tests

`WANDB_MODE=offline python -m pytest -q tests/` → **205 passed**, 0 failed (3.0 s).

### Other observations

- MuJoCo Warp prints `linesearch iterations limit reached - please increase
  ls_iterations beyond 20` (12 times in the smoke run). It comes from the solver
  when the untrained policy produces violent contacts. This is upstream behavior and
  harmless here.
- `torch.jit.script` deprecation and opentelemetry warnings come from dependencies.
- `logs/` and `wandb/` outputs are gitignored, so runs leave the tree clean.
- `cProfile` cannot run `train.py` as `__main__`: tyro fails to resolve postponed
  annotations (`NameError: ManagerBasedRlEnvCfg`). Profile through a driver that
  imports `supermimic.scripts.train.main` instead.
