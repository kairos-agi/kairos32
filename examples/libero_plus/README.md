English | [简体中文](README_zh.md)

# LIBERO-Plus

## 1. Purpose and input

Closed-loop evaluation of **Kairos3.2-WAM-14B-Generalist** on LIBERO-Plus: the LIBERO tasks under camera, robot, language, light, background, noise and layout perturbations, from a bare machine to the
success rate. `input/protocol.json` lists the pinned protocol: 10030 jobs /
10030 episodes, 5 denoising steps, 36 / 16 action steps predicted / executed
per policy call, and the first 8 jobs used by the quick mode. Assets: `assets.zip` from huggingface.co/datasets/Sylvest/LIBERO-plus (~9 GB).

## 2. Run

From the repository root, on a Linux node with NVIDIA GPUs (EGL rendering) and the CUDA 12.6 toolkit:

```bash
bash examples/libero_plus/run.sh --quick 8     # smoke test, first 8 jobs
bash examples/libero_plus/run.sh                # full protocol
```

`run.sh` runs four steps; completed installs are reused (model files are re-verified by full SHA256 on each run, which reads about 44 GB but downloads nothing) — see the repository README for the options:

1. `scripts/setup_env.sh`: Python 3.10.19, the model environment, the pinned simulator sources and venvs;
2. `scripts/setup_assets.sh libero_plus`: the benchmark assets, checked against the reference inventory;
3. `scripts/get_models.sh`: the generalist checkpoint, Qwen3.5-9B and the Wan2.2 VAE;
4. `scripts/run_benchmark.sh libero_plus`: binds and verifies the pinned evaluator, CPU preflight, starts one policy
   server per GPU and the simulator workers, and evaluates.

## 3. Expected result

The summary is written to `examples/libero_plus/output/result.json`. Historical files under `expected/` are not a verified reference for this Generalist protocol. A successful exit confirms complete receipts, not a target success rate.
