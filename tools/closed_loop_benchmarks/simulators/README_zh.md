[English](README.md) | 简体中文

# 固定版本的仿真器配置

这些固定版本和补丁已与 `launch_420k_6n.sh` 实际使用的仿真器源码及已安装的 Python 模块进行过比对。下面的上游归档可以重建全部 **23,561 个已记录的源码/配置文件**。

| 来源 | 固定的上游版本 | 核心运行时包 |
|---|---|---|
| LIBERO | `8f1084e3132a39270c3a13ebe37270a43ece2a01` | MuJoCo 2.3.7, robosuite 1.4.0 |
| LIBERO Plus | `4976dc30028e805ff8094b55501d532c48fec182` | 与 LIBERO 共用 venv |
| RoboCasa50 | `756598a5be52e052339bb2d957426e39015c2afb` (`v0.2`) | MuJoCo 3.2.6, robosuite 1.5.1, NumPy 1.23.3 |
| RoboTwin | `bf44be51cf5717a5595ce59447f2cf5263d2aa95` | SAPIEN 3.0.0b1, mplib 0.2.1, PyTorch 2.4.1 |
| cuRobo | `v0.7.6`（归档的 SHA-256 已固定） | CUDA 12.6 构建工具包 |

`sources.lock.json` 包含归档 URL/校验和、逐文件的 SHA-256 值、经过验证的 wheel URL/校验和以及补丁。`locks/` 记录了四个仿真器 venv 各自安装的全部包版本。可编辑（editable）包从固定版本的源码安装。

## 安装

请使用 **Linux x86_64、Python 3.10.19**、支持 EGL/Vulkan 的 NVIDIA 驱动、C++ 构建工具链，以及供 cuRobo 使用的 CUDA 12.6（`nvcc`）。在 Ubuntu 上，所需系统库包括 `libegl1 libgl1 libglib2.0-0 libvulkan1 libmagickwand-dev`；还需安装构建工具、`patch` 和 `ffmpeg`。CUDA 可从 [NVIDIA 归档页面](https://developer.nvidia.com/cuda-12-6-0-download-archive)获取。模型服务使用独立的环境（即仓库的 requirements）。

在仓库根目录下运行：

```bash
export CUDA_HOME=/usr/local/cuda-12.6
python3 tools/closed_loop_benchmarks/simulators/setup.py \
  --env-root tools/closed_loop_benchmarks/env --install \
  --python /path/to/python3.10
```

省略 `--install` 时只拉取源码、打补丁并校验。已有的源码树只会被校验，不会被覆盖；在已有的 venv 上安装会被拒绝。下载内容会被缓存并做校验和检查。各个包按固定版本安装，不重新解析依赖，随后应用经过审计的仿真器 wheel 和本地补丁。不要为了 LIBERO Plus 而升级共享的 LIBERO 环境。

请使用[评测指南](../../../docs/EVALUATION_zh.md#下载仿真器环境和资源)中“下载仿真器环境和资源”一节所给的链接，借助固定版本源码树中的下载脚本，下载大型场景/机器人资源。Plus 归档应放在 `sources/LIBERO-plus/libero/libero/` 下；能安全处理根前缀的解压辅助脚本以 `configure_libero_plus.py` 提供（运行前设置 `KAIROS_BENCHMARK_ENV_ROOT`，并将 `assets.zip` 放到 `env/cache/libero-plus-assets.zip`，然后用 LIBERO venv 运行它）。安装程序会分别为 LIBERO 和 Plus 写入包含本地路径的配置。

安装和资源准备完成后：

```bash
python3 tools/closed_loop_benchmarks/simulators/setup.py \
  --env-root tools/closed_loop_benchmarks/env \
  --verify-only --verify-packages --verify-assets
```

压缩的资源清单会检查文件是否存在及其大小，并对静态文本、XML、URDF 和配置文件检查 SHA-256；网格、纹理和其他二进制资源只按大小检查。RoboTwin 部署配置会与用本地根路径渲染、经过哈希校验的模板进行比对；模板本身仍保留其原始的 SHA-256 校验。在共享存储上，资源审计可能需要几分钟。已知缺失的 RoboCasa50 资源仍会报为失败；参见[发布就绪状态](../../../docs/RELEASE_READINESS_zh.md)。

## 包含的本地改动

- **RC50：** 保留该运行时删除 NumPy 版本断言的改动，以及该运行时的 `macros_private.py`；MuJoCo/robosuite 检查仍然保留。lock 文件仍会安装 NumPy 1.23.3。上游的 README/许可证声明均予以保留。
- **SAPIEN：** 以 UTF-8 读取 URDF/SRDF，并修正 `.srdf` 文件名的构造方式。
- **mplib：** 保留 RoboTwin 对规划器的改动，即从 screw 规划的失败条件中移除 `collide`。这会改变规划器行为，不得省略。
- 与记录的官方 wheel 相比，robosuite 1.4.0/1.5.1 中未发现 Python 源码差异；上述其他固定版本的仿真器代码中也未发现差异。

补丁的应用已在原始下载的源码/wheel 上测试过；重建出的文件与记录的运行时 SHA-256 值一致。

上游许可证保留在各自的下载内容中；打过补丁的组件的许可证复制在 `licenses/` 中。本仓库不重新分发任何仿真器资源或编译好的 wheel。
