[English](README.md) | 简体中文

# LIBERO-Plus

## 1. 目的与输入

在 LIBERO-Plus（即在相机、机器人、语言、光照、背景、噪声和布局扰动下的 LIBERO 任务）上对 **Kairos3.2-WAM-14B-Generalist** 进行闭环评测，从一台裸机一直跑到成功率。`input/protocol.json` 列出了固定的评测协议：10030 个作业（job）/ 10030 个 episode（回合）、5 个去噪步、每次策略调用预测 / 执行 36 / 16 个动作步，以及快速模式所用的前 8 个作业。资源：来自 huggingface.co/datasets/Sylvest/LIBERO-plus 的 `assets.zip`（约 9 GB）。

## 2. 运行

在仓库根目录下，于配备 NVIDIA GPU（EGL 渲染）和 CUDA 12.6 工具包的 Linux 节点上运行：

```bash
bash examples/libero_plus/run.sh --quick 8     # smoke test, first 8 jobs
bash examples/libero_plus/run.sh                # full protocol
```

`run.sh` 依次执行四个步骤；已完成的安装会被复用（每次运行都会对模型文件做完整的 SHA256 重新校验，需要读取约 44 GB 数据，但不会下载任何内容）——各选项参见仓库 README：

1. `scripts/setup_env.sh`：Python 3.10.19、模型环境、固定版本的仿真器源码及其 venv；
2. `scripts/setup_assets.sh libero_plus`：基准资源，并对照参考清单进行检查；
3. `scripts/get_models.sh`：generalist checkpoint、Qwen3.5-9B 和 Wan2.2 VAE；
4. `scripts/run_benchmark.sh libero_plus`：绑定并校验固定版本的评测器，进行 CPU 预检，在每张 GPU 上启动一个策略服务，并启动仿真器 worker，然后开始评测。

## 3. 预期结果

汇总结果写入 `examples/libero_plus/output/result.json`。`expected/` 下的历史文件并不是本 Generalist 协议经过验证的参考结果。成功退出只说明回执（receipt）完整，并不代表达到了某个目标成功率。
