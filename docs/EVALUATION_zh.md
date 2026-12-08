[English](EVALUATION.md) | 简体中文

# 基准评测

闭环评测器位于 [`tools/closed_loop_benchmarks`](../tools/closed_loop_benchmarks)，沿用参考基准运行的评测协议。基础模型的开环检查见 [`examples/base_openloop_libero`](../examples/base_openloop_libero)。

一键示例（`examples/<benchmark>/run.sh`，基于 `scripts/` 构建）会配置好环境，并按本协议在单节点上运行一个基准。下文介绍的八节点启动器会同时运行全部基准，是复现完整结果最快的方式。

## 协议

启动器使用随附的归一化文件评测参考 Generalist EMA checkpoint。将 `KAIROS_CHECKPOINT` 设为该 checkpoint 的本地路径。

| 基准 | 预测步数 | 重新规划前执行步数 |
|---|---:|---:|
| LIBERO | 36 | 16 |
| LIBERO Plus | 36 | 16 |
| RoboCasa50 | 36 | 24 |
| RoboTwin | 64 | 40 |

该方案使用 **8 节点 × 8 GPU**，每块 GPU 运行四个仿真 worker，去噪步数为 5。RoboTwin 的 clean 和 randomized 两个划分分别报告。打包的清单在这四个基准上共包含 23,230 个 episode（回合）。在本协议中，RoboCasa50 使用 24 个共享的原生任务。

## 原生推理

评测器使用本仓库的 `kairos.inference.policy.build_model` 和原生 DiT 实现。基准的输出头和输入编码器在严格加载 checkpoint 之前显式构建。条件输入、图像变换、UAS 几何和归一化均为本仓库模块；不需要任何外部训练代码、导入路由或运行时 monkeypatch。旧版 checkpoint 文件中的遗留元数据键仍可读取，以保持文件兼容性。

权重、VAE/文本编码器资源、GPU 依赖、仿真器和场景资源需另行准备，详见下文。

### 固定数值配置

仅仅让权重、归一化和 episode 种子一致，并不足以保证动作完全相同。FLA 基于计时的 Triton 配置选择可能取决于新启动的服务所处理的第一个请求。微小的动作差异就可能改变闭环结果。

如需使用 [A800 profile](../assets/evaluation/a800-kernel-profile.json) 进行对比，请在仓库根目录下，于启动器和服务端两个环境中都执行 `export KAIROS_EVAL_KERNEL_PROFILE="$PWD/assets/evaluation/a800-kernel-profile.json"`，并确保每个 worker 上的文件内容完全一致。评测器会在推理前检查 PyTorch 和 CUDA 版本、GPU 计算能力、kernel 源码哈希以及所选配置。已纳入 profile 的 kernel 若出现新的配置键会直接报错；在使用该输入前，需要先扩展覆盖范围并重新验证。不设置该变量则保留基于计时的选择方式。

服务在 `/health` 的 `numerical_execution` 字段下公开所应用 profile 的摘要。Checkpoint 回执、episode 结果和 RC50 最终报告都会保留这一标识，服务检查和续跑检查会拒绝不兼容的配置。一个 profile 在部分请求上通过验证，并不代表它对另一个基准也具备覆盖或成功率一致性。请先用该基准的真实输入完成验证，再对比匹配的初始状态和 episode 结果。

## 下载仿真器环境和资源

请使用[固定版本的仿真器安装器](../tools/closed_loop_benchmarks/simulators/README_zh.md)，以获得确切的源码版本、依赖版本和本地补丁。下面的上游指南提供公开资源下载；请在固定版本的源码树中使用它们的脚本。这些资源不包含我们的模型权重或归一化文件。

| 基准 | 源码 / 安装 | 资源 |
|---|---|---|
| LIBERO | [官方仓库](https://github.com/Lifelong-Robot-Learning/LIBERO#installation) | BDDL、初始状态和基础资源均在仓库中。[演示数据下载](https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets)对推理而言是可选的。 |
| LIBERO Plus | [官方仓库](https://github.com/sylvestf/LIBERO-plus#-installation) | [官方资源压缩包](https://huggingface.co/datasets/Sylvest/LIBERO-plus/tree/main)：将 `assets.zip` 解压到 `LIBERO-plus/libero/libero/`。 |
| RoboCasa50 | [RoboCasa](https://github.com/robocasa/robocasa)，[安装指南](https://robocasa.ai/docs/introduction/installation.html) | 使用兼容的 RoboCasa50 源码中的 `robocasa/scripts/download_kitchen_assets.py`。请固定兼容的源码版本。 |
| RoboTwin 2.0 | [官方仓库](https://github.com/RoboTwin-Platform/RoboTwin) | [官方安装与下载指南](https://robotwin-platform.github.io/doc/usage/robotwin-install.html)包含机器人、物体和场景资源。 |

LIBERO 和 Plus 共用一个仿真器环境。RC50 还需要另外单独准备一个 RLDX kitchen checkout，其中包含 `generalist/rc50/experiment.json` 中列出的打过补丁的源码（版本 `021f77618318b96eab3a7de2665a2e7813a1dfca`）。将 `RLDX_ROOT` 设为它的绝对路径，`RLDX_SIM_PYTHON` 设为它的 kitchen Python，并把 kitchen 资源安装到该 checkout 中。CPU 计划会校验源码哈希和已安装版本。图形环境配置完成后，正式启动器还会导入 kitchen 修复模块，并检查带 `_get_geoms` 的 robosuite 1.5.1、MuJoCo 3.2.6 和 Gymnasium 0.29.1。仅靠标准仿真器安装器无法复现 RC50。

## 模型与归一化包

[Generalist 包](../tools/closed_loop_benchmarks/checkpoints/Generalist/)固定了 checkpoint 文件名、字节数、文件头摘要、推理配置和各基准的统计量。RC50 还会用 `generalist/rc50/actionnorm_0p85pct.json`（0.85% 抖动）替换其基础统计量。每个策略服务在 rollout 开始前都必须报告该变体的摘要。

## 准备现有运行时

请在本地提供兼容的运行时：使用带 NVIDIA GPU 的 Linux，并确保无头 EGL 可正常工作。参考模型栈使用 Python 3.10、PyTorch 2.6、CUDA 12.6 和 A800 80 GB GPU。在 `tools/closed_loop_benchmarks/` 下准备以下路径：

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

在这些本地路径上安装固定版本的环境和资源（请就地创建环境，不要从其他路径复制过来）。`cache/` 和 `results/` 要保留在本次部署内部，不要链接到之前评测的输出。

`activate.sh` 必须将 `KAIROS_BENCHMARK_ENV_ROOT` 设为本次部署的 `env/`。LIBERO Plus 需要 `env/sources/LIBERO-plus` 及其独立的配置。RoboTwin 需要 `env/sources/RoboTwin`、资源以及专家种子验证支持。请使用仿真器安装器固定的软件包版本。

## 外部权重与环境

使用 [`scripts/eval-Generalist.env.example`](../scripts/eval-Generalist.env.example) 让一个干净的 checkout 指向外部资源。`KAIROS_EVAL_RUNTIME` 指的是上文准备好的 `env/` 目录，而不是 shell 脚本或 Conda 环境。该示例会把它的运行时、prefix、工具以及可用的仿真器输入挂接到当前 checkout 上，但绝不会导入其中的缓存和以往结果。对于不可变的模型挂载，运行一次 `python3 scripts/check_eval_assets.py --full` 即可。每次启动都会检查 Qwen 和 VAE 的文件大小，以及较小的配置文件和 tokenizer 的摘要；`--full` 还会校验全部权重字节。运行时必须在其当前位置与本主机兼容。若要切换到其他运行时，请使用另一个干净的 checkout。

有两个 Generalist 文件的张量布局和张量数据完全相同（SHA-256 `51436498a69d0ed8bd107d0ed73f18198c9a23c8e838d2ba4ae46fdfc44fc9cc`）。原始 EMA 文件包含推理元数据；Hub 导出版本只有 `format=pt`，评测器无法直接运行。使用原始文件时，将 `KAIROS_CHECKPOINT` 设为完整的文件即可。使用 Hub 导出版本时，请执行一次以下命令，目标位置需可写，且剩余空间足以容纳一个 21.6 GB 的文件：

```bash
export KAIROS_GENERALIST=/shared/downloads/model.safetensors
export KAIROS_EVAL_WEIGHTS_DIR=/shared/prepared/Generalist
export KAIROS_TEXT_ENCODER=/shared/models/Qwen3.5-9B
export KAIROS_VAE=/shared/models/Wan2.2_VAE.pth
bash scripts/get_models.sh
export KAIROS_CHECKPOINT="$KAIROS_EVAL_WEIGHTS_DIR/model.safetensors"
```

安装器会检查输入文件的完整摘要；对于发布的导出版本，它会写出相同的张量字节，并附上固定的推理元数据。安装前还会校验输出文件的完整摘要。[reference.json](../tools/closed_loop_benchmarks/checkpoints/Generalist/reference.json) 记录了全部三种标识。本地副本可离线使用；从 Hub 下载导出版本则需要该仓库的访问权限。kitchen 配置和 CPU 计划命令见 [RC50 示例](../examples/robocasa50/README_zh.md)。

## 启动

在全部八个 worker 上把 checkout 放在同一个共享路径下。在仓库根目录下，将部署绑定到这一最终路径，并**在启动 worker 之前执行一次**文件校验：

```bash
python3 tools/closed_loop_benchmarks/prepare_deployment.py
(cd tools/closed_loop_benchmarks && shasum -a 256 -c SHA256SUMS)
```

这一步会校验冻结的代码并检查可移植的部署回执，但不会安装依赖。然后检查其中一个分片：

```bash
MLP_WORKER_NUM=8 MLP_ROLE_INDEX=0 \
  bash tools/closed_loop_benchmarks/launch.sh --plan
```

`--plan` 仍然需要外部运行时和模型预检。它只打印队列信息，不运行仿真。

调度八个节点，每个节点有八块可见 GPU。在每个节点上设置 `MLP_WORKER_NUM=8`，并设置**各不相同的 `MLP_ROLE_INDEX`（0 到 7）**，然后在每个节点上运行一个启动器：

```bash
bash tools/closed_loop_benchmarks/launch.sh
```

资源由调度器分配；该脚本不会提交云端任务。启动器会选择固定的 checkpoint，校验模型/归一化约定，启动 HTTP 策略服务并分发仿真作业（job）。它只接受 `--plan` 或不带参数，不会转发任意 CLI 参数。更换 checkpoint 或协议需要另行验证的配置。

## 验证原生模型结构

激活模型的 Python 环境后，在仓库根目录下运行：

```bash
KAIROS_NATIVE_PROFILE=Generalist PYTHONPATH=.:tools/closed_loop_benchmarks python \
  tools/closed_loop_benchmarks/verify_native_checkpoint.py \
  --checkpoint "$KAIROS_CHECKPOINT"
```

该命令在 meta 设备上检查 checkpoint 的张量名称和形状。

## 结果与重启

整套评测在 rank 0 上运行 RC50，并把 LIBERO、Plus 和 RoboTwin 分配到七个调度分片上。对单次执行使用 `scripts/report.py --benchmark NAME --results DIR --output report.json` 生成报告。报告会检查清单和每个作业的总数，并拒绝不完整或混杂的分片。RoboTwin 的 clean 和 randomized 结果各需要 5,000 个 episode。调度分片可以在同一个结果标签内续跑。完整的 RLDX 运行支持 `bash scripts/run_benchmark.sh robocasa50 --gpus 0`，在单个设备上处理全部八个逻辑分片。`--quick 1` 示例会重放 RLDX PnPCounterToSink 参考用例（构造种子 42，重置种子 231），并在推理前校验记录的初始状态。完整 RC50 总是新建一个 `env/results/rc50/run.*` 目录（可用 `RC50_RESULTS_ROOT` 覆盖其父目录）；只有在 episode 表和修复报告都成功之后，才会发布最终回执。示例脚本会写出 `examples/<benchmark>/output/result.json`。

常见故障：

- **缺少运行时/导入/资源：** 恢复所需的环境和源码挂载；除根目录的 `requirements.txt` 外，各仿真器还使用各自固定版本的环境。
- **部署路径不匹配：** 在最终路径下运行 `prepare_deployment.py`。
- **Checkpoint/归一化/约定不匹配：** 恢复已绑定的文件，而不是绕过校验。
- **EGL 故障：** 检查 NVIDIA 驱动在所分配 GPU 上是否可见，以及仿真器渲染是否正常。
