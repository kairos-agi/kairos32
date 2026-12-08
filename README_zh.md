[English](README.md) | 简体中文

# Kairos 3.2

<p align="center">
    <img src="assets/logo_kairos.png" width="500"/>
</p>

<p align="center">
    💜 <a href="https://kairos-agi.github.io/kairos32_website/">项目主页</a> &nbsp;&nbsp;|&nbsp;&nbsp;
    <picture><source media="(prefers-color-scheme: dark)" srcset="assets/icons/github-mark-white.svg"><img src="assets/icons/github-mark.svg" height="16" alt="GitHub"/></picture> <a href="https://github.com/kairos-agi/kairos32">GitHub</a> &nbsp;&nbsp;|&nbsp;&nbsp;
    <img src="assets/icons/huggingface.svg" height="16" alt="Hugging Face"/> <a href="https://huggingface.co/collections/ACERobotics/kairos32-6b0aa4eaf7764becbf7ab2f4">Hugging Face</a> &nbsp;&nbsp;|&nbsp;&nbsp;
    <img src="assets/icons/modelscope.png" height="16" alt="ModelScope"/> <a href="https://modelscope.cn/collections/kairos-team/Kairos32">ModelScope</a> &nbsp;&nbsp;|&nbsp;&nbsp;
    📑 <a href="https://arxiv.org/abs/2612.00978">技术报告</a>
</p>

-----

**Kairos 3.2** 是**首个原生面向 Agent 的基础世界-动作模型（WAM）**，也是**开源 WAM 中第一视角预训练规模最大**的模型。它以**可操控性**为核心——即高层通用 Agent 与可靠物理执行器之间的契约。Kairos 3.2 基于 **Latent2Real 预训练范式**，在 **20 万小时第一视角视频**及其**指令树**（共 22.9 亿条多粒度指令）上完成预训练。单个 Kairos 3.2 模型即可跨本体执行原子指令、子任务、任务与长程目标——覆盖单臂与双臂机械臂、灵巧手乃至完整的人形机器人全身控制——同时对分布外（OOD）变化、未见过的零样本任务以及单次人类演示都展现出很强的泛化能力。

<p align="center">
    <img src="assets/kairos32_teaser.png" width="100%"/>
</p>

本仓库包含 Kairos 3.2 的模型代码，以及 **Kairos3.2-WAM-14B-Base** 和 **Kairos3.2-WAM-14B-Generalist** 两套权重，支持一键复现仿真基准、基于任意 LeRobot 数据集在你自己的机器人上进行后训练、部署，并提供 Agent 接口。

## 🔥 最新动态

- **2026 年 12 月 7 日**：📦 开源 [**Kairos-Data**](dataset/README_zh-CN.md)，包含 **2.6 万+ 小时**的第一视角与机器人视频及多粒度指令树标注。
- **2026 年 11 月 30 日**：📑 发布 Kairos 3.2 [技术报告](https://arxiv.org/abs/2612.00978)。
- **2026 年 11 月 27 日**：🚀 发布 **Kairos3.2-WAM-14B-Base** 与 **Kairos3.2-WAM-14B-Generalist**，同时开放推理代码、一键基准复现代码，以及适用于任意 LeRobot 数据集的后训练代码。

## ✨ 亮点

- 🧭 **首个原生面向 Agent 的基础 WAM——以可操控性为核心。** 原生面向 Agent 意味着必须具备可操控性：面对同一个观测，Kairos 3.2 会执行当前指令所指定的任何内容——原子指令、子任务、任务、长程目标或人类演示——并在指令变化时立即切换。
- 📈 **开源 WAM 中规模最大的第一视角预训练——且仍在持续扩展。** 借助**指令树**与 **Latent2Real** 范式进行预训练，随着第一视角预训练规模从 5 万小时扩展到 **20 万小时**，Kairos 3.2 在 G1 少样本任务上的成功率从 **46.4% 提升至 75.0%**。它还能**跨本体**泛化、泛化到**分布外**场景、执行**未见过的零样本任务**，并能**仅凭一段人类视频通过上下文学习**掌握新任务。
- 🏆 **一个通用 checkpoint，多个基准均达 SOTA。** **单个通用 checkpoint** 配合 JiL Agent，在 **LIBERO-Plus（96.5%）**、**RoboTwin 2.0（90.6%）** 和 **RoboCasa50（84.2%）** 上均刷新了最佳水平：Kairos 作为 System 1 在端侧运行，平均**每个 episode（回合）仅调用 1.09 次**云端 System 2 规划器，**76.4% 的 episode 可独立完成**。经后训练的动作条件世界模型在 **WorldFailBench 全部 6/6 项指标上排名第一**；Kairos 3.2 以 **4B** 的 Video DiT 在 **PAI-Bench-G 上排名第一**，超越了参数量最高达 **27B** 的模型。

<p align="center">
  <img src="assets/demo_wall/01_whole-body.webp" width="32%" alt="全身操作"/>
  <img src="assets/demo_wall/02_bimanual.webp" width="32%" alt="双臂协同"/>
  <img src="assets/demo_wall/03_long-horizon.webp" width="32%" alt="长程多步"/>
  <br/>
  <img src="assets/demo_wall/04_deformable-articulated.webp" width="32%" alt="可形变与铰接物体"/>
  <img src="assets/demo_wall/05_semantic-grounding.webp" width="32%" alt="语义理解"/>
  <img src="assets/demo_wall/06_ood-generalization.webp" width="32%" alt="分布外泛化"/>
  <br/>
  <img src="assets/demo_wall/07_zeroshot-new-skills.webp" width="32%" alt="零样本新技能"/>
  <img src="assets/demo_wall/08_zeroshot-new-compositions.webp" width="32%" alt="零样本新组合"/>
  <img src="assets/demo_wall/09_in-context-learning.webp" width="32%" alt="上下文学习"/>
</p>

## 🌟 Kairos 3.2 框架

<p align="center">
    <img src="assets/kairos32_architecture_execution.png" width="100%"/>
</p>

Kairos 3.2 将冻结的 **Qwen3.5-9B** VLM 与 **4.05B 的 Kairos Video DiT** 和 **1.24B 的 Latent2Real Action DiT** 相结合，在同一个预训练主干中统一了多粒度指令理解、视觉预见与跨本体物理控制。其核心是 **Latent2Real**：它将从无标注视频中学到的大规模潜在运动先验迁移为可执行的物理控制，既不引入训练冲突，也没有视频 rollout 带来的延迟：

- **Latent2Real Action DiT（MoT-in-MoT 与 Dual-FFN）。** 外层的 Mixture-of-Transformers 耦合 Video DiT 与 Action DiT，内层的 MoT 则耦合 32 维潜在动作（latent action）流与 256 维物理动作流。两条动作流**共享全部 32 层注意力与条件调制层**，使从 20 万小时视频中学到的视觉-动作时序对齐能够直接迁移到物理控制；同时，**各自独立的 FFN 与投影头（Dual-FFN）** 避免了跨空间干扰。
- **单次前向的未来视频草图 + 潜在-物理动作联合去噪（co-denoising）。** Video DiT 在**单次前向传播**中同时编码已观测的历史与带噪的未来槽位，并缓存各层的 key 和 value，从而提供低频的空间视觉草图。Action DiT 复用这份缓存，对潜在动作与物理动作进行联合去噪，补充高频的运动动态（部署时只解码物理动作）。

### 🌳 指令树：实现原生面向 Agent 的指令理解

我们并不为整个 episode 只配一个粗粒度的任务标签，而是将每条第一视角演示和机器人演示分解为嵌套的行为区间，并为其配上从原子指令（"抬起左手"）、子任务、任务到长程目标的各级指令（**2.86 亿个节点 / 22.9 亿条指令**）。因此，预训练会让执行器与在线规划器下发的任意粒度指令对齐。我们在 [**Kairos-Data**](dataset/README_zh-CN.md) 中开源了 **2.6 万+ 小时**视频的指令树标注。

<p align="center">
    <img src="dataset/assets/zh-CN/pouch-tree.webp" width="100%" alt="包装袋检查、扫码和装箱视频，同步展示指令树高亮和中文指令。"/>
</p>

### 🔀 双重动作监督与 OmniUAS：实现跨本体执行

与此同时，Kairos 从第一视角数据和机器人数据中提取两种互补的动作信号：**32 维潜在动作**，用于从无标注视频中挖掘稠密的运动先验；以及 **256 维 OmniUAS 物理动作**，在统一的物理时钟接口下对齐人手、单臂与双臂机器人、灵巧手和人形机器人全身控制。

<p align="center">
    <img src="assets/k32_omni_uas.png" width="85%"/>
</p>

## 📦 模型

| 模型 | 说明 | 下载 |
|---|---|---|
| **Kairos3.2-WAM-14B-Base** | 用于后训练的预训练基座模型 | [🤗 ACERobotics/Kairos3.2-WAM-14B-Base](https://huggingface.co/ACERobotics/Kairos3.2-WAM-14B-Base) |
| **Kairos3.2-WAM-14B-Generalist** | 适用于全部仿真基准的单一 checkpoint | [🤗 ACERobotics/Kairos3.2-WAM-14B-Generalist](https://huggingface.co/ACERobotics/Kairos3.2-WAM-14B-Generalist) |
| Qwen3.5-9B | 冻结的文本编码器 | [🤗 Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) |
| Wan2.2 VAE | 冻结的视频 VAE | [🤗 Wan-AI/Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B)（`Wan2.2_VAE.pth`） |

选择一个配置（profile）即可：下载器会准备所选的 Kairos checkpoint，以及共用的 Qwen 和 VAE 资源。请在仓库根目录下、已安装 `huggingface_hub==1.8.0` 的 Python 3.10+ 环境中运行（下文的模型环境已包含该依赖）。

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

两个配置共用 `checkpoints/Qwen3.5-9B` 和 `checkpoints/Wan2.2-TI2V-5B`。可通过 `--root /path/to/models`（或 `KAIROS_MODELS_DIR`）指定共享存放位置，并相应地 source `<root>/base.env` 或 `<root>/generalist.env`。下载器会依据 [`scripts/models.lock.json`](scripts/models.lock.json) 校验完整文件的 SHA256 值，记录解析得到的发布版本（revision），并在每次运行时对已有文件做完整校验。`--verify-only` 会离线重新执行完整的 SHA 校验；`--plan` 只显示所选内容，不进行下载。

`scripts/get_models.sh` 是为兼容现有仿真器脚本而保留的封装脚本；不带参数时默认选择 Generalist。它使用同一个下载器，并写入评测器所需的 `env/models.env`。下载的 Generalist 权重会先按当前评测器的发布 SHA256 进行校验，再安装为 `tools/closed_loop_benchmarks/checkpoints/Generalist/model.safetensors`。安装过程会恢复固定版本的推理元数据，并写入评测器要求的完成标记。原始的下载文件或本地源文件保持不变。`KAIROS_EVAL_WEIGHTS_DIR` 可修改安装目录。之后的运行会在完整 SHA256 校验通过后离线复用已安装的 checkpoint，因此重复运行示例时，Generalist 无需访问 Hub（仅在文件缺失时才需要下载 Qwen/VAE）。如果你的 Hub 账号无法获取锁定版本的 Generalist 导出文件，可以通过 `--generalist-file` 从完全一致的本地发布文件安装。关于复用本地文件、版本锁定和访问要求，请参阅[模型下载](docs/MODEL_DOWNLOADS_zh.md)。

权重和仿真器环境已经放在共享盘上？请使用[外部环境模板](scripts/eval-Generalist.env.example)和 [RC50 说明](examples/robocasa50/README_zh.md)。该模式会跳过下载和安装。

已发布模型的文件、校验和以及输入/输出约定：[`docs/MODEL_ZOO_zh.md`](docs/MODEL_ZOO_zh.md)。

## 📈 评测

### 🏆 仿真基准

以下为固定评测协议下的成功率（%）。Agent 一行为通用 checkpoint 与 JiL Agent 的组合：Kairos 作为 System 1 在端侧运行，仅在需要时调用云端 System 2 规划器——**平均每个 episode 调用规划器 1.09 次**，其中 **76.4% 的 episode 由 Kairos 独立完成**。

| 方法 | LIBERO | LIBERO-Plus | RoboTwin 2.0（平均） | RoboCasa50 |
|---|:---:|:---:|:---:|:---:|
| **Kairos3.2-WAM-14B-Generalist** | 98.3 | 92.9 | 82.8 | 83.1 |
| **Kairos 3.2 + JiL Agent** | — | 96.5 | 90.6 | 84.2 |
| **Kairos 3.2 + JiL Agent + AC 世界模型反馈** | — | — | 91.3 | — |

最后一行在 RoboTwin 2.0 上加入了世界模型反馈：后训练得到的动作条件（AC）世界模型预测各候选动作的执行结果，执行器在动作执行前选出最优候选（C2C 92.8 / C2R 89.9）。


### 🎬 具身视频生成与动作条件世界建模

- **PAI-Bench-G（机器人子集）—— 排名第一（SOTA）：** 以 4B 的 Video DiT 取得 **85.54 Overall / 94.07 Domain-VQA**，领先于 PF-Cosmos 16B（85.17）、ABot-PhysWorld+DPO 14B（84.91）、PF-Wan 27B（82.23）和 Veo 3.1（80.45）。
- **WorldFailBench（RoboTwin）—— 全部 6/6 项指标排名第一：** SFE **0.586** ↓、SPC **0.138** ↑、TFE **0.144** ↓、TPC **0.444** ↑、OA **0.683** ↑、GE **0.380** ↓，超越 Cosmos-Predict-2.5、DreamDojo、Ctrl-World、GE-Sim 2.0、DW05、A2World 和 BWM。

<p align="center">
  <a href="assets/videos/paibench/robot_019_comparison.mp4"><img src="assets/videos/cards/robot_019.webp" width="80%" alt="Kairos 3.2（4B，左）对比 PF-Cosmos（16B，右）。把锅放进水槽。指令不符（锅没有放进水槽）。"/></a><br/>
  <a href="assets/videos/paibench/robot_096_comparison.mp4"><img src="assets/videos/cards/robot_096.webp" width="80%" alt="Kairos 3.2（4B，左）对比 PF-Cosmos（16B，右）。端着托盘右转。违反物理规律（物体悬浮）。"/></a><br/>
  <a href="assets/videos/inhouse/comparison/episode_000000.mp4"><img src="assets/videos/cards/episode_000000.webp" width="80%" alt="Kairos 3.2（4B，左）对比 PF-Cosmos（16B，右）。关上微波炉门。几何错误（门过长）。"/></a>
</p>

## ⚡ NVIDIA Jetson Thor 推理

Kairos 3.2 Generalist 的 BF16 checkpoint 可以在 MAXN 模式下、配备 128 GB 统一内存的 Jetson AGX Thor 开发者套件上运行。KRT RC7 镜像使用 PyTorch 2.9.1、CUDA 13.0 和 cuDNN 9.23.2。

两组测试均使用 RoboCasa50 微波炉任务的第一帧观测。每次调用输入一张 224 × 672 的三相机 RGB 图像、机器人状态和指令，返回 36 个动作。PyTorch BF16 基线使用 5 个去噪步；KRT RC7 使用 3 步，并启用 CUDA Graphs 和混合精度。

| 配置 | 延迟（ms/次，均值 / P90） | GPU 利用率（均值，%） | GPU 分配中位数（GiB） | 系统内存中位数（GiB） |
|:---:|:---:|:---:|:---:|:---:|
| 基线（PyTorch BF16） | 746.08 / 748.41 | 93.9 | 25.96 | 44.94 |
| 优化后（KRT RC7，默认设置） | **98.28 / 98.57** | **97.4%** | 21.21 | 42.46 |

在 5 次预热调用之后，PyTorch 测量 10 次 batch 为 1 的预测，KRT 测量三批、每批 10 次预测。计时范围从解码后的输入开始，到动作返回 CPU 为止。延迟和内存使用全部计时批次的数据，GPU 利用率使用每次运行中最后 10 次预测。GPU 分配属于 Thor 统一内存的一部分。

KRT RC7 将每个动作块的平均延迟从 746.08 ms 降至 98.28 ms，实现了 **7.59 倍加速**。

### 复现

[拉取 RC7 镜像并在 Jetson Thor 上运行 Generalist 示例](examples/generalist_thor/README_zh.md)

## 🔧 安装

环境要求：Linux x86_64 与 NVIDIA GPU（已在 8 × A800 80 GB 上测试），驱动需支持仿真器所需的 EGL / Vulkan 渲染，以及 CUDA 12.6 工具包。系统软件包（Ubuntu）：`build-essential patch ffmpeg libegl1 libgl1 libglib2.0-0 libvulkan1 libmagickwand-dev`。

```bash
git clone https://github.com/kairos-agi/kairos32.git && cd kairos32
export CUDA_HOME=/usr/local/cuda-12.6
bash scripts/setup_env.sh
```

`setup_env.sh` 会在 `tools/closed_loop_benchmarks/env/` 下一次性构建全部内容（之后的运行只做校验）：Python 3.10.19、**模型环境**（`env/prefixes/kairos`：PyTorch 2.6、`requirements.txt`，以及从源码编译的 flash-attn、causal-conv1d 和 NVIDIA apex）、固定版本的仿真器源码（压缩包和本地补丁均经 SHA-256 校验），以及四个仿真器环境（LIBERO / LIBERO-Plus、RoboCasa50、带 cuRobo 的 RoboTwin）。整个过程约需一小时，大部分时间用于编译。

如果只运行基座模型示例或进行后训练，模型环境就足够了。你可以使用 `tools/closed_loop_benchmarks/env/prefixes/kairos/bin/python`，也可以直接安装：

```bash
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126
pip install -U pip setuptools wheel ninja packaging
pip install --no-build-isolation -r requirements.txt
bash scripts/install_apex.sh python
export PYTHONPATH=$PWD:$PYTHONPATH
```

Apex 安装脚本固定使用 commit `4db5403`，并显式应用一个仅涉及 Python 层的 Torch 2.6 兼容补丁（类型注解与原生 autograd 分发）；原生 CUDA 扩展保持不变。`KAIROS_APEX_SOURCE` 可以指向同一份固定版本的源码或原始 wheel；无法识别的归一化代码会被直接拒绝，而不会被静默打补丁。详见[安装与发布状态](docs/RELEASE_READINESS_zh.md)。

## 🧪 示例

| 示例 | 功能 | 命令 |
|---|---|---|
| [`base_openloop_libero`](examples/base_openloop_libero/README_zh.md) | 在 32 个 LIBERO 窗口上计算基座模型的开环动作误差，并与参考预测进行比较 | `python examples/base_openloop_libero/run.py` |
| [`libero`](examples/libero/README_zh.md) | LIBERO（4 个任务套件，2,000 个 episode），从仿真器搭建到成功率 | `bash examples/libero/run.sh` |
| [`libero_plus`](examples/libero_plus/README_zh.md) | LIBERO-Plus（加入扰动的 LIBERO，10,030 个 episode） | `bash examples/libero_plus/run.sh` |
| [`robotwin`](examples/robotwin/README_zh.md) | RoboTwin 2.0（50 个双臂任务，含 clean 与 randomized 设置，10,000 个 episode） | `bash examples/robotwin/run.sh` |
| [`robocasa50`](examples/robocasa50/README_zh.md) | RoboCasa50 厨房任务（1,200 个 episode） | `bash examples/robocasa50/run.sh` |

完整的 RC50 评测需要 RLDX 厨房运行时，默认使用 8 张 GPU；传入 `--gpus 0` 可在单张 GPU 上串行运行同样的 1,200 个 episode。若只想运行固定的 RLDX 参考 episode，请传入 `--quick 1 --gpus 0 --workers-per-gpu 1`；其仿真器要求见 [RC50 示例](examples/robocasa50/README_zh.md)。对于 LIBERO、LIBERO-Plus 和 RoboTwin，可加上 `--quick 8` 只运行前 8 个作业（job）做冒烟测试（几分钟而非几小时），并用 `--gpus 0,1,2,3` 指定 GPU。评测协议（checkpoint、归一化、提示词、图像变换、动作分块、随机种子）均已固定，并在每次运行前进行校验；详见 [`docs/EVALUATION_zh.md`](docs/EVALUATION_zh.md)。

## 🛠️ 后训练

### 后训练所需模型

```bash
# Kairos3.2-WAM-14B-Base
hf download ACERobotics/Kairos3.2-WAM-14B-Base --local-dir checkpoints/Kairos3.2-WAM-14B-Base
# frozen text encoder and video VAE, from their authors
hf download Qwen/Qwen3.5-9B --local-dir checkpoints/Qwen3.5-9B
hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --local-dir checkpoints/Wan2.2-TI2V-5B
# CD-LAM, only needed to extract latent actions for co-denoising
hf download yufanwei/CD-LAM models/lam/model.pt \
    --revision 2a02c07f4f5d1b731e0cf4e4fa1b9767ed592c1f --local-dir checkpoints/CD-LAM

export KAIROS_PRETRAINED=checkpoints/Kairos3.2-WAM-14B-Base/model.safetensors
export KAIROS_TEXT_ENCODER=checkpoints/Qwen3.5-9B
export KAIROS_VAE=checkpoints/Wan2.2-TI2V-5B/Wan2.2_VAE.pth
```

### 在你自己的机器人上后训练

Kairos 可以读取任意 **LeRobot v2.x** 数据集。你只需描述哪些列对应哪些 UAS 槽位——可从 [`configs/posttrain/examples/`](configs/posttrain/examples) 中挑选最接近的示例作为起点（单臂 6 自由度、单臂 7 自由度末端执行器、ALOHA 式双臂、带头部和腰部的双 7 自由度机械臂、Unitree G1 人形机器人、LIBERO）。

```bash
export KAIROS_DATA=/path/to/my_dataset
export KAIROS_STATS=$KAIROS_DATA/kairos_uas_stats.json
cp configs/posttrain/examples/single_arm_6dof_gripper.py configs/posttrain/my_robot.py   # edit the EDIT block

# 1. normalization statistics
python tools/compute_uas_stats.py --config configs/posttrain/my_robot.py --output $KAIROS_STATS

# 2. latent actions for co-denoising (recommended, see docs/LATENTS.md; skipped only in the quick action-only mode)
python tools/extract_latents.py --root $KAIROS_DATA --camera observation.images.front \
    --cdlam-ckpt checkpoints/CD-LAM/models/lam/model.pt --out $KAIROS_DATA/kairos_latents
python tools/compute_latent_stats.py --latents $KAIROS_DATA/kairos_latents \
    --output $KAIROS_DATA/kairos_latents/latent_action_qstats.json
export KAIROS_LATENT_STATS=$KAIROS_DATA/kairos_latents/latent_action_qstats.json

# 3. train (per node; 2 nodes x 8 GPUs shown)
accelerate launch --config_file configs/accelerate/zero1.yaml \
    --num_processes 16 --num_machines 2 --machine_rank $NODE_RANK \
    --main_process_ip $MASTER_ADDR --main_process_port 29500 \
    tools/train.py --config configs/posttrain/my_robot.py --work_dir work/my_robot
```

**推荐流程与快速上手。** 我们推荐提取潜在动作（第 2 步），并像预训练时一样采用联合去噪进行后训练，这样效果最好。如果想快速上手，可以跳过第 2 步，并在配置中设置 `CO_LATENT = None`（仅动作后训练）：此时联合去噪关闭，训练和推理都只使用 UAS 动作。这种方式可以正常运行，但效果并非最优。

如需保留部分 episode 用于评测，请在配置中列出训练用的 episode（`data.train` 中的 `episodes=[...]`），其余的不要列入。

### 示例：LIBERO

在四个 LIBERO 任务套件上联合后训练一个模型，并在仿真器中进行闭环评测；按以下步骤可复现 **97.6% 的平均成功率**（第 15000 步）。该次训练尚未完全收敛，其目的在于验证后训练流程配置正确。参考结果表、评测协议及细节见 [`docs/EXAMPLES_zh.md`](docs/EXAMPLES_zh.md#libero)。

```bash
SUITES="libero_spatial libero_object libero_goal libero_10"
for s in $SUITES; do   # LeRobot v2.1, 20 Hz; the converter rebuilds absolute targets and skips the one broken video
  hf download IPEC-COMMUNITY/${s}_no_noops_1.0.0_lerobot --repo-type dataset --local-dir data/$s
  python tools/convert_libero.py --src data/$s --dst data/${s}_kairos
done
export KAIROS_DATA=data/libero_spatial_kairos,data/libero_object_kairos,data/libero_goal_kairos,data/libero_10_kairos
export KAIROS_STATS=data/libero_uas_stats.json KAIROS_LATENT_STATS=data/libero_latent_stats.json
python tools/compute_uas_stats.py --config configs/posttrain/examples/libero.py --output $KAIROS_STATS
for s in $SUITES; do
  python tools/extract_latents.py --root data/${s}_kairos --camera observation.images.image \
      --cdlam-ckpt checkpoints/CD-LAM/models/lam/model.pt --out data/${s}_kairos/kairos_latents
done
python tools/compute_latent_stats.py --output $KAIROS_LATENT_STATS --latents data/libero_*_kairos/kairos_latents
# 4 nodes x 8 GPUs, global batch 64, 15000 steps (about 11 h on A800); run on every node
accelerate launch --config_file configs/accelerate/zero1.yaml --num_processes 32 --num_machines 4 \
    --machine_rank $NODE_RANK --main_process_ip $MASTER_ADDR --main_process_port 29500 \
    tools/train.py --config configs/posttrain/examples/libero.py --work_dir work/libero
# closed loop in the LIBERO simulator, 4 suites x 500 episodes, one node with 8 GPUs
LIBERO_PYTHON=/path/to/libero-env/bin/python \
  bash tools/eval_libero.sh work/libero/step-15000.safetensors eval/step-15000
```

| 第 15000 步 | spatial | object | goal | 10 | 平均 |
|---|---|---|---|---|---|
| raw | 99.8 | 98.6 | 97.0 | 95.0 | **97.6** |
| EMA | 98.8 | 100.0 | 96.2 | 93.6 | 97.2 |

raw 对应 `step-15000.safetensors`，EMA 对应 `step-15000-ema.safetensors`；成功率（%）基于每个任务套件 500 个 episode 统计。

### 评测与部署

```bash
# open-loop error on held-out episodes, per field and in your robot's own units
python tools/eval_openloop.py --config configs/posttrain/my_robot.py \
    --checkpoint work/my_robot/step-15000-ema.safetensors --episodes 180-199 --output eval.json
```

```python
from kairos.inference.policy import KairosPolicy

policy = KairosPolicy('configs/posttrain/my_robot.py', 'work/my_robot/step-15000-ema.safetensors')
out = policy.predict(images={'observation.images.front': rgb, 'observation.images.wrist': wrist_rgb},
                     state={'observation.state': state}, prompt='put the cup on the plate')
actions = out['columns']['action']     # [32, action_dim] in your dataset's units and layout
```

### Agent 接口

Kairos 为 Agent 提供了一套标准接口：一个模型服务和四个工具——`get_wam_status`、`observe_robot`、`propose_wam_actions` 和 `execute_chunk`。规划器或支持函数调用（function calling）的 LLM 可以借助它们，用任意粒度的指令操控机器人，并决定每个动作块实际执行多少步（详见 [`docs/AGENT_API_zh.md`](docs/AGENT_API_zh.md)）。

```bash
python -m kairos.agent.server --config configs/posttrain/my_robot.py \
    --checkpoint work/my_robot/step-15000-ema.safetensors --port 8000
```

```python
from kairos.agent.client import KairosClient
from kairos.agent.tools import KairosAgentTools

tools = KairosAgentTools(KairosClient('http://localhost:8000'), my_robot)   # my_robot: observe() / execute(chunk)
obs = tools.observe_robot()
goal = tools.propose_wam_actions(obs['observation_id'], 'grasp the cup handle')   # task, subtask or atomic motion
res = tools.execute_chunk(obs['observation_id'], goal['goal_id'], steps=8)     # run 8 rows, then observe again
tools.schemas()                                   # JSON tool schemas for LLM function calling
```

## ⚙️ 脚本选项

| 变量 | 使用方 | 含义 |
|---|---|---|
| `CUDA_HOME` | `setup_env.sh` | CUDA 12.6 工具包（用于编译 cuRobo、flash-attn 和 apex） |
| `KAIROS_MODEL_PYTHON` | `setup_env.sh` | 复用已有的模型环境，而不重新构建 |
| `KAIROS_DOWNLOAD_CACHE` | `setup_env.sh` | 预先下载好的压缩包和 wheel 所在目录（会按锁文件校验） |
| `PIP_INDEX_URL`, `KAIROS_TORCH_INDEX`, `KAIROS_APEX_SOURCE` | `setup_env.sh` | 软件包索引源和 apex 源码 |
| `KAIROS_ASSET_SOURCE` | `setup_assets.sh` | 从已有的 `env/sources` 复制缺失的资源，而不是重新下载 |
| `KAIROS_GENERALIST`, `KAIROS_TEXT_ENCODER`, `KAIROS_VAE` | `get_models.sh` | 使用本地权重，而不是下载 |

## 📖 文档

| 文档 | 内容 |
|---|---|
| [`docs/DATA_zh.md`](docs/DATA_zh.md) | 数据集要求与 UAS-256 布局 |
| [`docs/EXAMPLES_zh.md`](docs/EXAMPLES_zh.md) | 单臂、双臂、末端执行器和人形机器人的映射实例 |
| [`docs/LATENTS_zh.md`](docs/LATENTS_zh.md) | 用于联合去噪的 CD-LAM 潜在动作 |
| [`docs/TRAINING_zh.md`](docs/TRAINING_zh.md) | 配置、参考训练方案、输出与断点续训 |
| [`docs/INFERENCE_zh.md`](docs/INFERENCE_zh.md) | 策略 API、动作块的执行、开环评测 |
| [`docs/AGENT_API_zh.md`](docs/AGENT_API_zh.md) | Agent 工具与 HTTP 模型服务 |
| [`docs/MODEL_ZOO_zh.md`](docs/MODEL_ZOO_zh.md) | 已发布的模型、文件与校验和 |
| [`docs/EVALUATION_zh.md`](docs/EVALUATION_zh.md) | 固定版本的仿真基准评测器及其评测协议 |
| [`docs/MODEL_DOWNLOADS_zh.md`](docs/MODEL_DOWNLOADS_zh.md) | 下载配置、本地权重与版本锁定 |
| [`docs/RELEASE_READINESS_zh.md`](docs/RELEASE_READINESS_zh.md) | 安装与发布状态 |

## 🗂️ 仓库结构

```
kairos/agent/                          Agent 工具、HTTP 模型服务与客户端（docs/AGENT_API.md）
kairos/config_helpers.py               将 checkpoint 中的模型开关应用到配置
kairos/datasets/                       LeRobot 数据加载器、UAS-256 schema 与归一化
kairos/inference/policy.py             KairosPolicy
kairos/latent/                         CD-LAM 潜在动作提取与窗口配对
kairos/pipelines/                      模型与扩散流水线
configs/accelerate/zero1.yaml          DeepSpeed ZeRO-1 启动配置
configs/posttrain/example_lerobot.py   后训练配置（编辑其中的 EDIT 块）
configs/posttrain/examples/            同一配置在 6 种机器人设置下的版本（docs/EXAMPLES.md）
tools/closed_loop_benchmarks/          固定版本的评测器（带校验和；见 docs/EVALUATION.md）
tools/compute_latent_stats.py          潜在动作归一化统计
tools/compute_uas_stats.py             归一化统计
tools/convert_libero.py                LIBERO OSC 指令 -> 末端执行器绝对目标
tools/eval_libero.py, eval_libero.sh   在仿真器中进行 LIBERO 闭环评测
tools/eval_openloop.py                 开环评测
tools/extract_latents.py               逐 episode 提取 CD-LAM 潜在动作
tools/train.py                         训练器
scripts/get_models.sh                  权重，放到评测器预期的位置
scripts/run_benchmark.sh               单节点评测某个基准并给出成功率
scripts/setup_assets.sh                基准资源（按参考清单校验）
scripts/setup_env.sh                   Python 运行时、模型环境、仿真器源码及环境
examples/                              每个使用场景一个文件夹：README.md、run.py / run.sh、input/、expected/
```

## 👥 关于我们

本项目由 Kairos 团队开发和维护。我们专注于具身智能与世界模型，致力于构建真正理解物理世界并能在其中行动的通用智能。

## 📄 许可证

本项目基于 Apache License 2.0 发布（[LICENSE](LICENSE)；第三方代码见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)）。Qwen3.5-9B、Wan2.2 VAE 及各仿真器由其作者按各自的许可证分发。

## 📚 引用

如果 Kairos 对你有帮助，请引用：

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

## 🙏 致谢

感谢 [Wan2.2](https://github.com/Wan-Video/Wan2.2)、[Qwen3.5](https://huggingface.co/Qwen)、[DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio)、[flash-linear-attention](https://github.com/fla-org/flash-linear-attention)、[NVIDIA Apex](https://github.com/NVIDIA/apex)、[DreamDojo](https://github.com/NVIDIA/DreamDojo)、[CD-LAM](https://github.com/yufanwei/CD-LAM) 和 [LeRobot](https://github.com/huggingface/lerobot) 的作者们所做的开源贡献。

---
⭐ 如果 [Kairos](https://github.com/DAXIAORobotics/kairos) 对你有帮助，欢迎在 GitHub 上为我们点亮 Star！
