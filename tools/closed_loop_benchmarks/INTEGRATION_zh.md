[English](INTEGRATION.md) | 简体中文

# 闭环基准测试集成

入口：`bash tools/closed_loop_benchmarks/launch.sh`（8 节点 × 8 GPU）。默认 checkpoint 为基准模型 step-420000 的 EMA 0.999。预测/执行步数：LIBERO 36/16，LIBERO Plus 36/16，RoboCasa50 36/24，RoboTwin 64/40；五个去噪步。

模型加载器使用原生的 `kairos.inference.policy.build_model`、显式的基准测试预测头/输入编码器以及严格加载。提示词、缩放、几何和归一化辅助函数都是仓库的原生模块。不使用任何外部训练代码、导入路由或运行时模型补丁。对旧版 checkpoint 元数据键的支持仅出于文件格式兼容性。

对应的配置、契约（contract）和归一化文件已打包在 `checkpoints/420k` 中。权重、VAE/文本编码器、Python/CUDA 环境和仿真器资源需另行下载和配置。资源位置有变动时，请设置 `KAIROS_CHECKPOINT`、`KAIROS_VAE` 和 `KAIROS_TEXT_ENCODER`。

在新位置启动之前：

```bash
python3 tools/closed_loop_benchmarks/prepare_deployment.py
(cd tools/closed_loop_benchmarks && shasum -a 256 -c SHA256SUMS)
```

源码清单既校验评测器代码，也校验原生模型模块。代码一旦改动，就会产生不同的服务标识；历史结果目录不能被悄悄当作等价运行来复用。依赖、资源和启动说明参见 [EVALUATION_zh.md](../../docs/EVALUATION_zh.md)。
