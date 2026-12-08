English | [简体中文](EVALUATION_zh.md)

# Benchmark evaluation

The closed-loop evaluator is in
[`tools/closed_loop_benchmarks`](../tools/closed_loop_benchmarks).
It follows the evaluation protocol of the reference benchmark runs.
For the open-loop check of the base model, see
[`examples/base_openloop_libero`](../examples/base_openloop_libero).

The one-click examples (`examples/<benchmark>/run.sh`, built on `scripts/`) set up the environment and run
one benchmark on a single node with this protocol. The eight-node launcher described below runs all
benchmarks at once and is the fastest way to reproduce the full numbers.

## Protocol

The launcher evaluates the reference Generalist EMA checkpoint with the bundled
normalization files. Set `KAIROS_CHECKPOINT` to its local location.

| Benchmark | Predict | Execute before replanning |
|---|---:|---:|
| LIBERO | 36 | 16 |
| LIBERO Plus | 36 | 16 |
| RoboCasa50 | 36 | 24 |
| RoboTwin | 64 | 40 |

The recipe uses **8 nodes × 8 GPUs**, four simulation workers per GPU and five
denoising steps. RoboTwin reports clean and randomized splits separately.
The packaged inventory contains 23,230 episodes across these four
benchmarks. RoboCasa50 uses 24 shared native tasks in this protocol.

## Native inference

The evaluator uses this repository's `kairos.inference.policy.build_model` and
native DiT implementation. Benchmark output heads and input encoders are constructed
explicitly before strict checkpoint loading. Conditioning, image transforms, UAS
geometry and normalization are repository modules; no external training code, import
router or runtime monkeypatch is required.
Legacy metadata keys in older checkpoint files remain readable for file compatibility.

Weights, VAE/text-encoder assets, GPU dependencies, simulators and scene assets
are provided separately, as described below.

### Fixed numerical configuration

Matching weights, normalization and episode seeds is insufficient to guarantee
identical actions. FLA's timing-based Triton configuration selection can depend on
the first request handled by a fresh server. Small action differences can change
closed-loop outcomes.

For comparisons using the [A800 profile](../assets/evaluation/a800-kernel-profile.json), run
`export KAIROS_EVAL_KERNEL_PROFILE="$PWD/assets/evaluation/a800-kernel-profile.json"`
from the repository root in both the launcher and server
environments, with identical file contents on every worker. The evaluator checks
the PyTorch and CUDA versions, GPU compute capability, kernel source hashes and
selected configurations before inference. A new configuration key in a profiled
kernel raises an error; expand and revalidate coverage before using that input.
Leaving the variable unset retains timing-based selection.

The service exposes the applied profile digest under `numerical_execution` in
`/health`. Checkpoint receipts, episode results and RC50 final reports retain this
identity, and service and resume checks reject incompatible configurations. A
profile validated on some requests does not establish coverage or success-rate
parity for another benchmark. Compare matched initial states and episode outcomes
after validating its real inputs.

## Download simulator environments and assets

Use the [pinned simulator installer](../tools/closed_loop_benchmarks/simulators/README.md)
for exact source revisions, dependency versions and local patches. The upstream
guides below provide public asset downloads; use their scripts from the pinned
source trees. They do not include our model weights or normalization files.

| Benchmark | Source / installation | Assets |
|---|---|---|
| LIBERO | [Official repository](https://github.com/Lifelong-Robot-Learning/LIBERO#installation) | BDDL, initial states and base assets are in the repository. [Demonstration downloads](https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets) are optional for inference. |
| LIBERO Plus | [Official repository](https://github.com/sylvestf/LIBERO-plus#-installation) | [Official asset archive](https://huggingface.co/datasets/Sylvest/LIBERO-plus/tree/main): extract `assets.zip` into `LIBERO-plus/libero/libero/`. |
| RoboCasa50 | [RoboCasa](https://github.com/robocasa/robocasa), [installation guide](https://robocasa.ai/docs/introduction/installation.html) | Use `robocasa/scripts/download_kitchen_assets.py` from the compatible RoboCasa50 source. Pin the compatible source revision. |
| RoboTwin 2.0 | [Official repository](https://github.com/RoboTwin-Platform/RoboTwin) | [Official Install & Download guide](https://robotwin-platform.github.io/doc/usage/robotwin-install.html) includes robot, object and scene assets. |

LIBERO and Plus share a simulator environment. RC50 uses an additional, separately provisioned RLDX kitchen checkout with the patched sources listed in `generalist/rc50/experiment.json` (revision `021f77618318b96eab3a7de2665a2e7813a1dfca`). Set `RLDX_ROOT` to its absolute path and `RLDX_SIM_PYTHON` to its kitchen Python. Install the kitchen assets into that checkout. The CPU plan verifies source hashes and installed versions. After graphics setup the live launcher also imports the kitchen repair module and checks robosuite 1.5.1 with `_get_geoms`, MuJoCo 3.2.6 and Gymnasium 0.29.1. The standard simulator installer alone cannot reproduce RC50.

## Model and normalization bundle

The [Generalist bundle](../tools/closed_loop_benchmarks/checkpoints/Generalist/) pins the checkpoint filename, byte count, header digest, inference config and per-benchmark statistics. RC50 additionally replaces its base statistics with `generalist/rc50/actionnorm_0p85pct.json` (0.85% jitter). Each policy server must report the variant digest before rollouts start.

## Prepare the existing runtime

Provide a compatible runtime locally. Use Linux with NVIDIA GPUs and working headless EGL. The reference model stack
uses Python 3.10, PyTorch 2.6, CUDA 12.6 and A800 80 GB GPUs.
Provision these paths under `tools/closed_loop_benchmarks/`:

```text
env/
  activate.sh
  runtimes/python310/bin/python3
  prefixes/{kairos,libero,robocasa50,robotwin}/bin/python
  tools/cuda_126/
  sources/                 # matching simulator sources and assets
  config/{libero,libero_plus}/config.yaml
  cache/                   # new writable directory
  results/                 # new writable directory
```

Install the pinned environments and assets at these local paths (create the environments in
place rather than copying them from another path). Keep `cache/` and `results/` inside this deployment;
do not link them to the previous evaluation's outputs.

`activate.sh` must set `KAIROS_BENCHMARK_ENV_ROOT` to this deployment's `env/`.
LIBERO Plus needs `env/sources/LIBERO-plus` and its separate config. RoboTwin needs
`env/sources/RoboTwin`, assets and expert seed-validation support. Use the
package versions pinned by the simulator installer.

## External weights and environments

Use [`scripts/eval-Generalist.env.example`](../scripts/eval-Generalist.env.example) to point a clean checkout at external resources. `KAIROS_EVAL_RUNTIME` names the prepared `env/` directory described above, not a shell script or a Conda environment. The example attaches its runtime, prefixes, tools and available simulator inputs to this checkout. Its caches and prior results are never imported. Run `python3 scripts/check_eval_assets.py --full` once for an immutable model mount. Each launch checks Qwen and VAE file sizes and the small config and tokenizer digests; `--full` also verifies all weight bytes. The runtime must be compatible with this host at its current location. To switch to a different runtime use another clean checkout.

Two Generalist files have identical tensor layouts and identical tensor data (SHA-256 `51436498a69d0ed8bd107d0ed73f18198c9a23c8e838d2ba4ae46fdfc44fc9cc`). The original EMA includes the inference metadata. The Hub export has only `format=pt` and is not directly runnable by the evaluator. For the original, set `KAIROS_CHECKPOINT` to the completed file. For the Hub export, use the following once, with a writable destination and enough free space for a 21.6 GB file:

```bash
export KAIROS_GENERALIST=/shared/downloads/model.safetensors
export KAIROS_EVAL_WEIGHTS_DIR=/shared/prepared/Generalist
export KAIROS_TEXT_ENCODER=/shared/models/Qwen3.5-9B
export KAIROS_VAE=/shared/models/Wan2.2_VAE.pth
bash scripts/get_models.sh
export KAIROS_CHECKPOINT="$KAIROS_EVAL_WEIGHTS_DIR/model.safetensors"
```

The installer checks the input's full digest and, for the release export, writes the same tensor bytes with the pinned inference metadata. It verifies the full output digest before installing. [reference.json](../tools/closed_loop_benchmarks/checkpoints/Generalist/reference.json) records all three identities. A local copy works offline; downloading the export from the Hub requires access to that repository. For kitchen setup and the CPU plan command see the [RC50 example](../examples/robocasa50/README.md).

## Launch

Place the checkout at the same shared path on all eight workers. From the repo
root, bind the deployment to that final path and verify its files **once before
starting workers**:

```bash
python3 tools/closed_loop_benchmarks/prepare_deployment.py
(cd tools/closed_loop_benchmarks && shasum -a 256 -c SHA256SUMS)
```

This verifies frozen code and checks the portable deployment receipt; it does not
install dependencies. Then inspect one shard:

```bash
MLP_WORKER_NUM=8 MLP_ROLE_INDEX=0 \
  bash tools/closed_loop_benchmarks/launch.sh --plan
```

`--plan` still requires the external runtime and model preflight. It prints queue
information without running simulations.

Schedule eight nodes with eight visible GPUs each. Set `MLP_WORKER_NUM=8` and
a **different `MLP_ROLE_INDEX` from 0 to 7** on each node, then run one launcher
per node:

```bash
bash tools/closed_loop_benchmarks/launch.sh
```

The scheduler allocates resources; this script does not submit a cloud task.
The launcher selects the pinned checkpoint, validates model/normalization
contracts, starts HTTP policy services and distributes simulation jobs. It
accepts only `--plan` or no arguments; it does not forward arbitrary CLI flags.
A different checkpoint or protocol requires a separately validated configuration.

## Verify native model structure

With the model Python environment active, run from the repository root:

```bash
KAIROS_NATIVE_PROFILE=Generalist PYTHONPATH=.:tools/closed_loop_benchmarks python \
  tools/closed_loop_benchmarks/verify_native_checkpoint.py \
  --checkpoint "$KAIROS_CHECKPOINT"
```

This checks checkpoint tensor names and shapes on the meta device.

## Results and restart

The suite runs RC50 on rank zero and divides LIBERO, Plus and RoboTwin across seven scheduler shards. Use `scripts/report.py --benchmark NAME --results DIR --output report.json` on one execution. The report checks manifests and per-job totals and rejects incomplete or mixed shards. RoboTwin clean and randomized results each require 5,000 episodes. Scheduler shards can resume within the same result tag. The full RLDX run supports `bash scripts/run_benchmark.sh robocasa50 --gpus 0` to process all eight logical shards on a single device. The `--quick 1` example replays the RLDX PnPCounterToSink reference (constructor seed 42, reset seed 231) and verifies the recorded initial state before inference. Full RC50 always starts a fresh `env/results/rc50/run.*` directory (override the parent with `RC50_RESULTS_ROOT`); its final receipt is published only after the episode table and repair report succeed. The example scripts write `examples/<benchmark>/output/result.json`.

Common failures:

- **Missing runtime/import/assets:** restore the required environment and source
  mounts; the simulators use their own pinned environments in addition to root
  `requirements.txt`.
- **Deployment path mismatch:** run `prepare_deployment.py` at the final path.
- **Checkpoint/normalization/contract mismatch:** restore the bound files rather
  than bypassing validation.
- **EGL failure:** check NVIDIA driver visibility and simulator rendering on the
  assigned GPU.
