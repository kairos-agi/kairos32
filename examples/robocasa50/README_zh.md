[English](README.md) | 简体中文

# RoboCasa50（RLDX 厨房）

在仓库根目录下，将 [`scripts/eval-Generalist.env.example`](../../scripts/eval-Generalist.env.example) 复制到 Git 仓库之外，修改其中的绝对路径，然后运行：

```bash
source /path/to/your/eval.env
python3 scripts/check_eval_assets.py --full  # once for immutable model assets
python3 scripts/check_rc50_sources.py "$RLDX_ROOT" --assets
bash examples/robocasa50/run.sh --plan
bash examples/robocasa50/run.sh
```

`KAIROS_EVAL_RUNTIME` 用于选择一个已有的 Linux 部署；本示例会跳过安装程序和模型下载。代码检出目录及其 cache/results 目录必须可写。权重、运行时和厨房资源可以位于不同的挂载点。checkpoint 目录中需要有 `Generalist/.complete`，且其内容为 `Generalist`。若使用 Hub 上的 `model.safetensors`，**请先对其进行准备**，方法见[评测文档](../../docs/EVALUATION_zh.md#外部权重与环境)中“外部权重与环境”一节。仅仅重命名文件会丢失训练时的推理开关。

若要自行构建厨房环境而不是使用现成的环境，请在一台具备 Git、uv、可正常工作的 NVIDIA EGL 以及资源下载权限的 Linux 机器上运行 `bash scripts/setup_rc50_kitchen.sh /new/path/RLDX-1`。目标路径必须事先不存在。该脚本使用上游安装程序安装固定版本的仿真器和厨房资源，应用参考的 rollout 修改，然后对照参考检查八个文件。成功后，请设置脚本打印出的两个路径。网络步骤失败时会自动重试；除非已设置 `UV_DEFAULT_INDEX`，否则脚本会把 `pip` 配置的软件包索引（例如集群镜像）传给 uv；由于厨房客户端从不加载 flash-attn，脚本会跳过它的源码编译（设置 `INSTALL_FLASH_ATTN=1` 可恢复）。如果已安装评测器运行时，脚本会在上游渲染检查之前应用其 EGL 设置（`evaluation.graphics_bootstrap`），与 RC50 启动脚本的做法一致。若要复用已有的厨房代码检出，请将 `RLDX_ROOT` 指向它并运行上面的检查；未设置 `RLDX_SIM_PYTHON` 时，评测器使用 `$(dirname "$RLDX_ROOT")/envs/kitchen/bin/python`。

单 GPU 时使用 `bash examples/robocasa50/run.sh --gpus 0`，它会按顺序运行同样的八个逻辑分片。若要运行 RLDX 参考 episode（回合），请在同一个 RLDX 运行时下使用 `bash examples/robocasa50/run.sh --quick 1 --gpus 0 --workers-per-gpu 1`。它运行 PnPCounterToSink 的 episode 36，seed 231，layout/style 为 2/2，并使用原始的 720 步上限；该结果不计入 RLDX 分数。

完整协议默认使用八张 GPU、24 个任务、五条 lane（通道），每条 lane 十个 episode。每次预测 36 个动作、执行 24 个，使用 seed 42 和固定的 0.85% 抖动统计。生成报告需要全部 1,200 个 episode 的回执。`output/result.json` 汇总本次运行；历史上的快速模式参考结果来自另一套协议。
