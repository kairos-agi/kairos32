[English](RELEASE_READINESS.md) | 简体中文

# 安装与发布就绪状态

## 支持的模型环境

文档中的目标环境为 Linux x86_64、Python 3.10、Torch 2.6.0 搭配 CUDA 12.6。完整安装请使用 `scripts/setup_env.sh`，或使用 README 中仅针对 Base 的安装方法。两者现在都使用 `scripts/install_apex.sh`：NVIDIA Apex 固定在 `4db540366dd9e3c1545825550685f630e3efbe01`，其归一化模块会打上一个经过内容校验的 Python 兼容性补丁。该补丁把内置泛型注解改为 `typing.List` / `typing.Tuple`，并在 Torch 2.6 上选用 Apex 已有的原生 CUDA autograd 封装。它不会用 CPU 实现替换 RMSNorm，也不会改动原生库。这是一个显式的本地兼容性修改，而不是未经改动的上游安装。

此前在这一固定版本上的构建由于注解问题，在 Torch 2.6 下无法导入；custom_op RMSNorm 在组合检查中也会间歇性崩溃。相同的 Python 适配随后通过了 CUDA 检查。最终发布产物仍需验证完整的干净安装和推理；仅能成功导入并不构成模型验收结果。不要把这一推理兼容性安装方法当作支持训练/反向传播的证据。

`KAIROS_MODEL_PYTHON` 会转发到原始解释器路径，从而保留其虚拟环境。Hub 下载使用该模型环境中公开的 `huggingface_hub` API，因此不需要全局的 `hf` 可执行文件。冻结的仿真器软件包 lock 文件保持不变。

## 资源

RoboTwin 使用模型环境中的 Hub 客户端下载 `background_texture.zip`、`embodiments.zip` 和 `objects.zip`，校验压缩包内的路径后解压，并根据固定的模板生成配置。`${ASSETS_PATH}` 和 `$ASSETS_PATH` 都表示 **RoboTwin 仓库根目录**。生成的六个配置会与在本地根目录下渲染的已验证模板进行比较；静态文件和模板仍使用已发布清单中的校验和。

RoboCasa50 会下载固定版本上游注册表中的全部五组资源，包括 `aigen_objs`。它不使用无限制的 `yes` 管道。下载失败时会返回真实的退出状态，缓存中有效的压缩包会被保留以便恢复。不支持 HTTP Range 请求时会从零重新开始；已完成的部分下载可以直接提升为完整文件，无需重新获取。RoboCasa 和 RoboTwin 会丢弃属于本任务的损坏 ZIP 缓存，并重试一次下载；若再次损坏则仍然报错。不安全的压缩包路径会被直接拒绝，不做重试。解压后会进行完整的清单校验。`simulators/setup.py --verify-assets` 也使用同样的路径感知校验。

**尚未解决的资源交付问题：** 下载完所有已发布的压缩包后，RoboCasa50 仍然缺少同样的 56 个清单条目：3 个元数据文件、51 个空 XML 和 2 个非空 XML。发布方必须提供这些文件/生成步骤，或者确认应从参考清单中删除哪些具体条目。安装器在条目缺失时会继续报错。特别是以下两个文件不能用空占位文件代替：

- `robocasa/models/assets/objects/objaverse/bottled_drink/bottled_drink_4/1779437518_825926_970224.xml`
- `robocasa/models/assets/objects/objaverse/eggplant/eggplant_3/1791724905_0136955_3865748.xml`

一键资源脚本会把完整的缺失/不一致列表写入 `tools/closed_loop_benchmarks/env/cache/<benchmark>-asset-verification.json`。

## 结果与参考

- Base 示例在比较失败、返回非零状态之前，会先写出预测结果和指标。
- 仿真汇总能够容忍缺少完整参考（`full: null`）以及遗留的 TODO 占位符。
- 仿真的 `comparison_with_expected.passed` 仍为 `null`：已发布的参考目前没有明确的验收容差，也没有逐作业（per-job）清单。退出码 0 表示汇总成功，而不是策略通过了某个成功率标准。`status` 用于区分 `reference_unavailable` 和 `not_evaluated`。
- 现在每个 quick 输入列表都遵循固定的成本均衡调度器。评测器、任务、种子、checkpoint 格式定义（schema）、归一化和采样参数均保持不变。

在启用自动的策略质量验收之前，发布方仍需提供完整的基准结果、逐作业的参考清单，以及针对小规模示例的验收规则。

## 仍需做出的发布决定

1. 确认每个模型是匿名/公开访问还是需申请访问，并公布确切的下载版本/哈希。
2. 确认官方策略排行榜的名称、分数、对比协议和证据链接。
3. 解决上述 56 个资源条目，同时不放松对无关文件的检查。
4. 提供仿真容差和逐作业参考；不要从现有的 quick 总数中推断。
5. 补全计划中的 Thor 硬件/负载、测量数据、实时性目标、镜像和复现链接。
6. 决定未完成的对比展示列在发布时是填充还是隐藏。

这些工作流修复不会凭空生成任何缺失的分数、资源、容差或测量数据。
