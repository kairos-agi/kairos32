English | [简体中文](README_zh.md)

# RoboTwin 2.0

## 1. Purpose and input

Closed-loop evaluation of **Kairos3.2-WAM-14B-Generalist** on the 50 RoboTwin 2.0 dual-arm tasks, clean and domain-randomized scenes (policy trained on clean demonstrations), from a bare machine to the
success rate. `input/protocol.json` lists the pinned protocol: 100 jobs /
10000 episodes, 5 denoising steps, 64 / 40 action steps predicted / executed
per policy call, and the first 8 jobs used by the quick mode. Assets: robot, object and texture assets via the RoboTwin download script (~17 GB).

## 2. Run

From the repository root, on a Linux node with NVIDIA GPUs (EGL rendering) and the CUDA 12.6 toolkit:

```bash
bash examples/robotwin/run.sh --quick 8     # smoke test, first 8 jobs
bash examples/robotwin/run.sh                # full protocol
```

`run.sh` runs four steps; completed installs are reused (model files are re-verified by full SHA256 on each run, which reads about 44 GB but downloads nothing) — see the repository README for the options:

1. `scripts/setup_env.sh`: Python 3.10.19, the model environment, the pinned simulator sources and venvs;
2. `scripts/setup_assets.sh robotwin`: the benchmark assets, checked against the reference inventory;
3. `scripts/get_models.sh`: the generalist checkpoint, Qwen3.5-9B and the Wan2.2 VAE;
4. `scripts/run_benchmark.sh robotwin`: binds and verifies the pinned evaluator, CPU preflight, starts one policy
   server per GPU and the simulator workers, and evaluates.

## 3. Expected result

The summary is written to `examples/robotwin/output/result.json`. Historical files under `expected/` are not a verified reference for this Generalist protocol. A successful exit confirms complete receipts, not a target success rate.

`--quick 1 --gpus 0` replays scene seed 100026 at position zero using the full evaluation runner and its 100-description language pool. The simulator log records the selected instruction. On compute-capability 8.0 GPUs (A800/A100) `run.sh` pins the [A800 kernel profile](../../assets/evaluation/a800-kernel-profile.json) unless `KAIROS_EVAL_KERNEL_PROFILE` is already set (set it to an empty value to keep timing-based Triton selection); without it the reference episode can fail because timing-based kernel selection changes actions. See [Fixed numerical configuration](../../docs/EVALUATION.md#fixed-numerical-configuration).
