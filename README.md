# Kairos 3.2 · kairos32

<p align="center">
    <img src="assets/logo_kairos.png" width="500"/>
</p>

<p align="center">
    💜 Kairos Platform (coming soon) &nbsp;&nbsp;|&nbsp;&nbsp;
    <picture><source media="(prefers-color-scheme: dark)" srcset="assets/icons/github-mark-white.svg"><img src="assets/icons/github-mark.svg" height="16" alt="GitHub"/></picture> <a href="https://github.com/kairos-agi/kairos32">GitHub</a> &nbsp;&nbsp;|&nbsp;&nbsp;
    <img src="assets/icons/huggingface.svg" height="16" alt="Hugging Face"/> <a href="https://huggingface.co/collections/ACERobotics/kairos32-6b0aa4eaf7764becbf7ab2f4">Hugging Face</a> &nbsp;&nbsp;|&nbsp;&nbsp;
    <img src="assets/icons/modelscope.png" height="16" alt="ModelScope"/> <a href="https://modelscope.cn/collections/kairos-team/Kairos32">ModelScope</a> &nbsp;&nbsp;|&nbsp;&nbsp;
    📑 <a href="https://arxiv.org/abs/2612.00978">Technical Report</a>
</p>

-----

**Kairos 3.2** is the **first agent-native foundation world-action model (WAM)**, with the **largest-scale
egocentric pretraining among open-source WAMs**, built around **steerability** — the contract between a high-level
general-purpose agent and a reliable physical executor. Pretrained on **200K hours of egocentric video** with
**instruction trees** of 2.29B multi-granularity instructions under the **Latent2Real pretraining paradigm**, a single
Kairos 3.2 model follows atomic instructions, subtasks, tasks, and long-horizon goals across embodiments — from single- and dual-arm
manipulators to dexterous hands and full humanoid whole-body control — while generalizing strongly to out-of-distribution (OOD) shifts,
unseen zero-shot tasks, and one-shot human demonstrations.

<p align="center">
    <img src="assets/kairos32_teaser.png" width="100%"/>
</p>

This is [**kairos32**](https://github.com/kairos-agi/kairos32): the inference code of Kairos 3.2 with ready-to-run examples, an open-loop check of
the pretrained base model and one-click scripts that deploy each simulator and reproduce the simulation
benchmarks of the generalist checkpoint. Post-training on your own robot, the agent interface and the full
model documentation are in [**kairos-pt**](https://github.com/shanyou92/kairos-pt).

## 🔥 Latest News

- **Nov 30, 2026**: 📑 The Kairos 3.2 [technical report](https://arxiv.org/abs/2612.00978) is released.
- **Nov 27, 2026**: 🚀 Released inference examples for **Kairos3.2-WAM-14B-Base** and
  **Kairos3.2-WAM-14B-Generalist**, with post-training code in [**kairos-pt**](https://github.com/shanyou92/kairos-pt).

## ✨ Highlights

- 🧭 **First Agent-Native Foundation WAM — Steerability at Its Core.** Being agent-native demands steerability:
  from the same observation, Kairos 3.2 executes whatever the current instruction specifies — atomic instructions,
  subtasks, tasks, long-horizon goals, or a human demonstration — and pivots immediately when the instruction changes.
- 📈 **Largest-Scale Egocentric Pretraining Among Open-Source WAMs — Still Scaling.** Pretrained with **instruction trees**
  and the **Latent2Real** paradigm, Kairos 3.2 lifts G1 few-shot success from **46.4% to 75.0%** as egocentric
  pretraining scales from 50K to **200K hours**. It also generalizes **across embodiments** and to **OOD** scenes, executes **unseen zero-shot tasks**, and picks up new tasks **in context from a single human video**.
- 🏆 **One Generalist Checkpoint, SOTA Across Benchmarks.** A **single generalist checkpoint** sets the state of the
  art on **LIBERO-Plus (96.5%)**, **RoboTwin 2.0 (90.6%)** and **RoboCasa50 (84.2%)** with the JiL agent, where Kairos runs
  on-device as System 1 and calls the cloud System 2 planner only **1.09 times per episode**, completing
  **76.4% of episodes alone**. The post-trained action-conditioned world model ranks **#1 on all 6/6
  WorldFailBench metrics**, and Kairos 3.2 ranks **#1 on PAI-Bench-G** with a
  **4B** Video DiT, outperforming models up to **27B**.

<p align="center">
  <img src="assets/demo_wall/01_whole-body.webp" width="32%" alt="Whole-Body Manipulation"/>
  <img src="assets/demo_wall/02_bimanual.webp" width="32%" alt="Bimanual Coordination"/>
  <img src="assets/demo_wall/03_long-horizon.webp" width="32%" alt="Long-Horizon Multi-Step"/>
  <br/>
  <img src="assets/demo_wall/04_deformable-articulated.webp" width="32%" alt="Deformable &amp; Articulated"/>
  <img src="assets/demo_wall/05_semantic-grounding.webp" width="32%" alt="Semantic Grounding"/>
  <img src="assets/demo_wall/06_ood-generalization.webp" width="32%" alt="OOD Generalization"/>
  <br/>
  <img src="assets/demo_wall/07_zeroshot-new-skills.webp" width="32%" alt="Zero-Shot New Skills"/>
  <img src="assets/demo_wall/08_zeroshot-new-compositions.webp" width="32%" alt="Zero-Shot New Compositions"/>
  <img src="assets/demo_wall/09_in-context-learning.webp" width="32%" alt="In-Context Learning"/>
</p>

## 🌟 Kairos 3.2 Framework

<p align="center">
    <img src="assets/kairos32_architecture_execution.png" width="100%"/>
</p>

Kairos 3.2 pairs a frozen **Qwen3.5-9B** VLM with a **4.05B Kairos Video DiT** and a **1.24B Latent2Real Action DiT** to
unify multi-granularity instruction understanding, visual foresight, and cross-embodiment physical control in one
pretrained backbone.
At its core is **Latent2Real**, which transfers large-scale latent motion priors from unlabeled video into
executable physical control without training conflicts or video-rollout latency:

- **Latent2Real Action DiT (MoT-in-MoT &amp; Dual-FFN).** An outer Mixture-of-Transformers couples the Video DiT
  and Action DiT, while an inner MoT couples the 32-D latent and 256-D physical action streams. Both action streams
  **share all 32 attention and conditioning modulation layers** so visual–action temporal alignment learned from
  200K hours of video transfers directly to physical control, while **dedicated FFNs and projection heads
  (Dual-FFN)** prevent cross-space interference.
- **Single-pass future video sketch + joint latent–physical co-denoising.** The Video DiT encodes observed history
  and noisy future slots in **a single forward pass** and caches its layer-wise keys and values — providing a
  low-frequency spatial visual sketch. The Action DiT reuses that cache to co-denoise latent and physical
  actions jointly, supplying high-frequency motion dynamics (only physical actions are decoded
  at deployment).

### 🌳 Instruction trees for agent-native understanding

Rather than pairing an entire episode with one coarse task label, each egocentric and robot demonstration is
decomposed into nested behavioral intervals paired with instructions spanning atomic instructions ("lift the left
hand"), subtasks, tasks, and long-horizon goals (**286M nodes / 2.29B instructions**). Pretraining therefore aligns the
executor with whatever granularity an online planner issues. We open-source instruction-tree annotations for
**26K+ hours** of video in [**kairos-data**](https://github.com/shanyou92/kairos-data).

<p align="center">
    <img src="assets/ego_robot_tree_exm.png" width="100%"/>
</p>

### 🔀 Dual action supervision &amp; OmniUAS for cross-embodiment execution

In parallel, Kairos extracts two complementary action signals from egocentric and robot data: **32-D latent actions**, which unlock dense motion priors from unlabeled video, and **256-D OmniUAS
physical actions**, which align human hands, single- and dual-arm robots, dexterous hands, and humanoid whole-body
control under one unified physical-clock interface.

<p align="center">
    <img src="assets/k32_omni_uas.png" width="85%"/>
</p>

## 📦 Models

| Model | Description | Download |
|---|---|---|
| **Kairos3.2-WAM-14B-Base** | Pretrained base model for post-training | [🤗 ACERobotics/Kairos3.2-WAM-14B-Base](https://huggingface.co/ACERobotics/Kairos3.2-WAM-14B-Base) |
| **Kairos3.2-WAM-14B-Generalist** | One checkpoint for all simulation benchmarks | [🤗 ACERobotics/Kairos3.2-WAM-14B-Generalist](https://huggingface.co/ACERobotics/Kairos3.2-WAM-14B-Generalist) |
| Qwen3.5-9B | Frozen text encoder | [🤗 Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) |
| Wan2.2 VAE | Frozen video VAE | [🤗 Wan-AI/Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) (`Wan2.2_VAE.pth`) |

Choose one profile; the downloader prepares the selected Kairos checkpoint plus the shared Qwen and VAE assets.
Run from the repository root in a Python 3.10+ environment with `huggingface_hub==1.8.0` installed
(the model environment below already includes it).

```bash
# Base model / fixed open-loop example
python scripts/download_models.py --model base
source checkpoints/base.env
python examples/base_openloop_libero/run.py
```

```bash
# Generalist / simulation examples
python scripts/download_models.py --model generalist
source checkpoints/generalist.env
```

Both profiles reuse `checkpoints/Qwen3.5-9B` and `checkpoints/Wan2.2-TI2V-5B`.
Use `--root /path/to/models` (or `KAIROS_MODELS_DIR`) to choose a shared location;
source `<root>/base.env` or `<root>/generalist.env` accordingly.
The downloader checks full file SHA256 values from [`scripts/models.lock.json`](scripts/models.lock.json),
records the resolved release revision and fully verifies existing files on every run. `--verify-only` performs an
offline full SHA recheck; `--plan` shows the selection without downloads.

`scripts/get_models.sh` is a compatibility wrapper for the existing simulator scripts; without arguments
it selects Generalist. It uses the same downloader and writes the evaluator's `env/models.env`.
The Generalist download is verified against the current evaluator's release SHA256, then installed as
`tools/closed_loop_benchmarks/checkpoints/Generalist/model.safetensors`. Installation restores the
pinned inference metadata and writes the completion marker required by the evaluator.
The original downloaded or local source remains unchanged. `KAIROS_EVAL_WEIGHTS_DIR` changes the installation directory.
Later runs reuse an installed checkpoint offline after a full SHA256 check, so repeated example runs do not need Hub
access for Generalist (Qwen/VAE only if files are missing).
If the locked Generalist export is not available to your Hub account, install from the exact local release file with `--generalist-file`.
See [model downloads](docs/MODEL_DOWNLOADS.md) for local-file reuse, version pins and access requirements.

Already have the weights and simulator environments on a shared disk? Use the [external environment template](scripts/eval-Generalist.env.example) and [RC50 instructions](examples/robocasa50/README.md). This mode skips downloads and installations.

## 📈 Evaluation

### 🏆 Simulation benchmarks

Success rate (%) under the pinned protocol. The agent row pairs the generalist checkpoint with the JiL agent:
Kairos runs on-device as System 1 and calls the cloud System 2 planner only when needed — **1.09 planner calls per
episode on average**, with Kairos completing **76.4% of episodes alone**.

| Method | LIBERO | LIBERO-Plus | RoboTwin 2.0 (Avg.) | RoboCasa50 |
|---|:---:|:---:|:---:|:---:|
| **Kairos3.2-WAM-14B-Generalist** | 98.3 | 92.9 | 82.8 | 83.1 |
| **Kairos 3.2 + JiL agent** | — | 96.5 | 90.6 | 84.2 |


### 🎬 Embodied video generation &amp; action-conditioned world modeling

- **PAI-Bench-G (Robot Subset) — #1 SOTA:** **85.54 Overall / 94.07 Domain-VQA** with a 4B Video DiT, ahead of
  PF-Cosmos 16B (85.17), ABot-PhysWorld+DPO 14B (84.91), PF-Wan 27B (82.23), and Veo 3.1 (80.45).
- **WorldFailBench (RoboTwin) — #1 on all 6/6 metrics:** SFE **0.586** ↓, SPC **0.138** ↑, TFE **0.144** ↓, TPC
  **0.444** ↑, OA **0.683** ↑, GE **0.380** ↓ — outperforming Cosmos-Predict-2.5, DreamDojo, Ctrl-World, GE-Sim
  2.0, DW05, A2World, and BWM.

<p align="center">
  <a href="assets/videos/paibench/robot_019_comparison.mp4"><img src="assets/videos/cards/robot_019.webp" width="80%" alt="Kairos 3.2 (4B, left) vs. PF-Cosmos (16B, right). Put the pot in the sink. Instruction mismatch (pot not in sink)."/></a><br/>
  <a href="assets/videos/paibench/robot_096_comparison.mp4"><img src="assets/videos/cards/robot_096.webp" width="80%" alt="Kairos 3.2 (4B, left) vs. PF-Cosmos (16B, right). Turn right with the tray. Physics violation (floating object)."/></a><br/>
  <a href="assets/videos/inhouse/comparison/episode_000000.mp4"><img src="assets/videos/cards/episode_000000.webp" width="80%" alt="Kairos 3.2 (4B, left) vs. PF-Cosmos (16B, right). Close the microwave door. Geometry error (door too long)."/></a>
</p>

## ⚡ NVIDIA Jetson Thor Inference

The Kairos 3.2 Generalist BF16 checkpoint runs on a Jetson AGX Thor Developer Kit with 128 GB of unified memory in MAXN mode. The KRT RC7 image uses PyTorch 2.9.1, CUDA 13.0 and cuDNN 9.23.2.

Both runs use the first observation from the RoboCasa50 microwave task. Each call takes a 224 × 672 three-camera RGB image, robot state and instruction, and returns 36 actions. The PyTorch BF16 baseline uses five denoising steps. KRT RC7 uses three steps, CUDA Graphs and mixed precision.

| Configuration | Latency (ms/call, mean / P90) | GPU utilization (mean, %) | Median GPU allocation (GiB) | Median system RAM (GiB) |
|:---:|:---:|:---:|:---:|:---:|
| Baseline (PyTorch BF16) | 746.08 / 748.41 | 93.9 | 25.96 | 44.94 |
| Optimized (KRT RC7, default) | **98.28 / 98.57** | **97.4%** | 21.21 | 42.46 |

After five warm-up calls, we measured ten batch-one predictions for PyTorch and three batches of ten for KRT. Timing runs from decoded inputs to actions returned on the CPU. Latency and memory use all timed batches. GPU utilization uses the final ten predictions in each run. GPU allocation is part of the Thor’s unified memory.

KRT RC7 reduced mean latency from 746.08 to 98.28 ms per action chunk, a **7.59× speedup**.

### Reproduce

[Pull the RC7 image and run the Generalist example on Jetson Thor](examples/generalist_thor/README.md)

## 🔧 Install

Linux x86_64 with NVIDIA GPUs (tested on 8 × A800 80 GB), a driver with EGL / Vulkan rendering for the
simulators, and the CUDA 12.6 toolkit. System packages (Ubuntu): `build-essential patch ffmpeg libegl1 libgl1
libglib2.0-0 libvulkan1 libmagickwand-dev`.

```bash
git clone https://github.com/kairos-agi/kairos32.git && cd kairos32
export CUDA_HOME=/usr/local/cuda-12.6
bash scripts/setup_env.sh
```

`setup_env.sh` builds everything under `tools/closed_loop_benchmarks/env/`, once (later runs only verify):
Python 3.10.19, the **model environment** (`env/prefixes/kairos`: PyTorch 2.6, `requirements.txt`,
flash-attn, causal-conv1d and NVIDIA apex built from source), the pinned simulator sources (archives and
local patches checked by SHA-256) and the four simulator environments (LIBERO / LIBERO-Plus, RoboCasa50,
RoboTwin with cuRobo). It takes about an hour, mostly compiling.

For the base-model example only, the model environment is enough. Either use
`tools/closed_loop_benchmarks/env/prefixes/kairos/bin/python`, or install it directly:

```bash
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126
pip install -U pip setuptools wheel ninja packaging
pip install --no-build-isolation -r requirements.txt
bash scripts/install_apex.sh python
export PYTHONPATH=$PWD:$PYTHONPATH
```

The Apex installer pins commit `4db5403` and applies an explicit Python-only Torch 2.6
compatibility patch (annotations and native autograd dispatch); native CUDA extensions are unchanged.
`KAIROS_APEX_SOURCE` may point to the same pinned source or original wheel; unknown normalization code
is rejected rather than patched silently. See [installation and release status](docs/RELEASE_READINESS.md).

## 🧪 Examples

| Example | What it does | Command |
|---|---|---|
| [`base_openloop_libero`](examples/base_openloop_libero) | open-loop action error of the base model on 32 LIBERO windows, compared with reference predictions | `python examples/base_openloop_libero/run.py` |
| [`libero`](examples/libero) | LIBERO (4 suites, 2,000 episodes), from simulator setup to success rate | `bash examples/libero/run.sh` |
| [`libero_plus`](examples/libero_plus) | LIBERO-Plus (perturbed LIBERO, 10,030 episodes) | `bash examples/libero_plus/run.sh` |
| [`robotwin`](examples/robotwin) | RoboTwin 2.0 (50 dual-arm tasks, clean and randomized, 10,000 episodes) | `bash examples/robotwin/run.sh` |
| [`robocasa50`](examples/robocasa50) | RoboCasa50 kitchen tasks (1,200 episodes) | `bash examples/robocasa50/run.sh` |

Full RC50 requires the RLDX kitchen runtime. It defaults to eight GPUs; pass `--gpus 0` to run the same 1,200 episodes serially on one GPU. To run the pinned RLDX reference episode instead, pass `--quick 1 --gpus 0 --workers-per-gpu 1`; see the [RC50 example](examples/robocasa50/README.md) for its simulator requirements. For LIBERO, Plus and RoboTwin add
`--quick 8` for a smoke test on the first 8 jobs (minutes instead of hours), and `--gpus 0,1,2,3` to choose
GPUs. The evaluation protocol (checkpoint, normalization, prompts, image transforms, action chunking, seeds)
is pinned and verified before every run; see [`docs/EVALUATION.md`](docs/EVALUATION.md).

## ⚙️ Script options

| Variable | Used by | Meaning |
|---|---|---|
| `CUDA_HOME` | `setup_env.sh` | CUDA 12.6 toolkit (cuRobo, flash-attn and apex builds) |
| `KAIROS_MODEL_PYTHON` | `setup_env.sh` | reuse an existing model environment instead of building one |
| `KAIROS_DOWNLOAD_CACHE` | `setup_env.sh` | directory of pre-downloaded archives and wheels (checked against the lock) |
| `PIP_INDEX_URL`, `KAIROS_TORCH_INDEX`, `KAIROS_APEX_SOURCE` | `setup_env.sh` | package indexes and the apex source |
| `KAIROS_ASSET_SOURCE` | `setup_assets.sh` | copy missing assets from an existing `env/sources` instead of downloading |
| `KAIROS_GENERALIST`, `KAIROS_TEXT_ENCODER`, `KAIROS_VAE` | `get_models.sh` | local weights instead of downloads |

## 🗂️ Repository layout

```
examples/                        one folder per use case: README.md, run.py / run.sh, input/, expected/
scripts/setup_env.sh             Python runtime, model environment, simulator sources and environments
scripts/setup_assets.sh          benchmark assets, checked against the reference inventory
scripts/get_models.sh            weights, placed where the evaluator expects them
scripts/run_benchmark.sh         single-node evaluation of one benchmark and its success rate
tools/closed_loop_benchmarks/    pinned evaluator (checksummed; see docs/EVALUATION.md)
kairos/                          model code: DiT pipeline, UAS-256 action space, KairosPolicy
```

## 👥 About Us

Developed and maintained by the Kairos Team. We work on embodied intelligence and world models, with the mission
of building general intelligence that truly understands and acts in the physical world.

## 📄 License

Released under the Apache License 2.0 ([LICENSE](LICENSE); third-party code in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)). Qwen3.5-9B, the Wan2.2 VAE and the simulators are
distributed by their authors under their own licenses.

## 📚 Citation

If you find Kairos useful, please cite:

```bibtex
@article{kairos32,
  title   = {Kairos3.2: Steerability-Centric Scaling of World-Action Pretraining for Reliable Embodied Agents},
  author  = {You, Shan and Wang, Fei and Li, Wenhao and Zhang, Ruixuan and Lv, Feng and Zhang, Qiming and
             Li, Pu and Zhang, Zheng and Liu, Zeyu and Zhang, Yuwei and Zhu, Kangkang and Tao, Zhi and
             Wan, Cong and Zheng, Zhisheng and Tang, Qiao and Zhang, Ziyi and Wu, Qiang and Wu, Xiaoming and
             Fan, Xuzeng and Yin, Shaopeng and Jin, Bixuan and Su, Xiu and Huang, Tao and
             Loy, Chen Change and Tao, Dacheng and Wang, Xiaogang},
  journal = {arXiv preprint arXiv:2612.00978},
  year    = {2026}
}
```

## 🙏 Acknowledgements

We thank the authors of [Wan2.2](https://github.com/Wan-Video/Wan2.2), [Qwen3.5](https://huggingface.co/Qwen),
[DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio),
[flash-linear-attention](https://github.com/fla-org/flash-linear-attention), [NVIDIA Apex](https://github.com/NVIDIA/apex),
[DreamDojo](https://github.com/NVIDIA/DreamDojo), [CD-LAM](https://github.com/yufanwei/CD-LAM) and
[LeRobot](https://github.com/huggingface/lerobot) for their open-source contributions.

---
⭐ Star us on GitHub if you find [Kairos](https://github.com/DAXIAORobotics/kairos) helpful!
