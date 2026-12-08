[English](README.md) | 简体中文

# RoboTwin 2.0

## 1. 目的与输入

在 RoboTwin 2.0 的 50 个双臂任务上（包括干净场景和领域随机化场景；策略在干净场景的演示数据上训练）对 **Kairos3.2-WAM-14B-Generalist** 进行闭环评测，从一台裸机一直跑到成功率。`input/protocol.json` 列出了固定的评测协议：100 个作业（job）/ 10000 个 episode（回合）、5 个去噪步、每次策略调用预测 / 执行 64 / 40 个动作步，以及快速模式所用的前 8 个作业。资源：通过 RoboTwin 下载脚本获取的机器人、物体和纹理资源（约 17 GB）。

## 2. 运行

在仓库根目录下，于配备 NVIDIA GPU（EGL 渲染）和 CUDA 12.6 工具包的 Linux 节点上运行：

```bash
bash examples/robotwin/run.sh --quick 8     # smoke test, first 8 jobs
bash examples/robotwin/run.sh                # full protocol
```

`run.sh` 依次执行四个步骤；已完成的安装会被复用（每次运行都会对模型文件做完整的 SHA256 重新校验，需要读取约 44 GB 数据，但不会下载任何内容）——各选项参见仓库 README：

1. `scripts/setup_env.sh`：Python 3.10.19、模型环境、固定版本的仿真器源码及其 venv；
2. `scripts/setup_assets.sh robotwin`：基准资源，并对照参考清单进行检查；
3. `scripts/get_models.sh`：generalist checkpoint、Qwen3.5-9B 和 Wan2.2 VAE；
4. `scripts/run_benchmark.sh robotwin`：绑定并校验固定版本的评测器，进行 CPU 预检，在每张 GPU 上启动一个策略服务，并启动仿真器 worker，然后开始评测。

## 3. 预期结果

汇总结果写入 `examples/robotwin/output/result.json`。`expected/` 下的历史文件并不是本 Generalist 协议经过验证的参考结果。成功退出只说明回执（receipt）完整，并不代表达到了某个目标成功率。

`--quick 1 --gpus 0` 使用完整的评测运行器及其包含 100 条描述的语言池，在位置零重放场景种子 100026。仿真器日志会记录所选用的指令。在计算能力为 8.0 的 GPU（A800/A100）上，除非已设置 `KAIROS_EVAL_KERNEL_PROFILE`，`run.sh` 会固定使用 [A800 kernel profile](../../assets/evaluation/a800-kernel-profile.json)（将该变量设为空值可保留基于计时的 Triton kernel 选择）；如果不固定，基于计时的 kernel 选择会改变动作，参考 episode 可能失败。参见[固定数值配置](../../docs/EVALUATION_zh.md#固定数值配置)。
