[English](MODEL_DOWNLOADS.md) | 简体中文

# 模型下载

模型资源请使用 `scripts/download_models.py` 下载。三组资源——所选的 Kairos 主权重、Qwen3.5-9B 和 Wan2.2 VAE——都是必需的模型组件，而不是三种可互相替代的下载方式。下载器需要 Python 3.10+ 和 `huggingface_hub==1.8.0` 才能在线访问；计划模式和校验模式不会导入 Torch 或 Hub 客户端。

## 选择使用场景

```bash
python scripts/download_models.py --model base
source checkpoints/base.env
python examples/base_openloop_libero/run.py

# Separate alternative for simulator benchmarks:
python scripts/download_models.py --model generalist
source checkpoints/generalist.env

# Shared text encoder and VAE only, e.g. for the separate Thor release:
python scripts/download_models.py --model auxiliary
```

Base 和 Generalist 共用相同的辅助资源目录，但不会下载对方的主权重。在同一个根目录下运行两种模式时，会复用已有的辅助文件，不会重复下载。现有的 `bash scripts/get_models.sh` 仍是对 Generalist 的轻量封装；调用者可以把 `base`、`generalist` 或 `auxiliary` 作为第一个参数传入。模型下载逻辑只存在于这个 Python 工具中。`scripts/download_hf.py` 仍是用于下载仿真器**资源**的底层 API 辅助脚本。

## 存储、本地文件与激活

```text
checkpoints/                         # --root or KAIROS_MODELS_DIR can change this
  Kairos3.2-WAM-14B-Base/model.safetensors
  Kairos3.2-WAM-14B-Generalist/model.safetensors
  Qwen3.5-9B/                         # one shared copy
  Wan2.2-TI2V-5B/Wan2.2_VAE.pth        # one shared copy
  base.env / generalist.env / auxiliary.env
  <profile>.receipt.json
```

```bash
python scripts/download_models.py --model generalist --root /data/models \
  --generalist-file /shared/Generalist/model.safetensors \
  --text-encoder-dir /shared/Qwen3.5-9B --vae-file /shared/Wan2.2_VAE.pth
source /data/models/generalist.env
```

对应的环境变量为 `KAIROS_PRETRAINED`（仅 Base）、`KAIROS_GENERALIST`、`KAIROS_TEXT_ENCODER` 和 `KAIROS_VAE`。本地的 Base 文件和辅助文件会先校验，再创建符号链接。Generalist 的本地源文件在校验后直接交给发布安装器，不会替换 Hub 下载缓存；原始权重只读不写。已存在且内容一致的文件会被保留。下载根目录中缺失、损坏、属于其他发布版本或符号链接失效的文件会明确报错，而不会覆盖用户数据。（Generalist 的安装位置有所不同：与 main 分支一样，那里的符号链接会被安装后的普通文件替换；它原本指向的文件不会被修改。）缺失的文件绝不会通过下载根目录以下任何层级的符号链接来下载（根目录本身可以是链接）。对于不完整的、以链接方式接入的本地目录，绝不会通过下载向原始共享模型目录补全文件。本地覆盖项以绝对路径符号链接的形式发布；只挂载根目录的容器无法跟随这些链接，因此也要把源文件一并挂载。

Generalist 还会为现有的评测启动器写出 `tools/closed_loop_benchmarks/env/models.env`。Base 不会修改这个文件。激活脚本会清除另一种主权重对应的变量，以免无意中混用 Base 和 Generalist。自定义根目录使用 `<root>/<profile>.env`。

## Generalist 安装与发布标识

Generalist profile 跟随当前 main 分支的评测器发布版本，而不是历史上的 449k 权重。它的 Hub 来源是 [`ACERobotics/Kairos3.2-WAM-14B-Generalist`](https://huggingface.co/ACERobotics/Kairos3.2-WAM-14B-Generalist)。Base profile 保留其单独固定的 Base 版本。Generalist 只接受 `tools/closed_loop_benchmarks/checkpoints/Generalist/reference.json` 中记录的 Hub/native/portable 标识。

源文件 SHA 校验通过后，`scripts/install_eval_weight.py` 会在 `tools/closed_loop_benchmarks/checkpoints/Generalist/model.safetensors` 安装一个**普通文件**，并为 Hub 导出版本恢复固定的推理元数据。在写入 `Generalist/.complete` 之前会先校验语义绑定。环境文件指向安装后的文件；原始源文件保持不变。因此需要同时容纳下载文件和安装副本的空间。`--eval-weights-dir` / `KAIROS_EVAL_WEIGHTS_DIR` 可以更改安装目录。如果没有显式指定 `--generalist-file`，会优先把安装位置上已有的普通文件作为来源：先用 native/portable SHA256 对其校验，再离线复用，因此重复运行 `get_models.sh` / 示例时，Generalist 不会读取 Hub 副本，也不需要 Hub 访问权限。只有当该文件仍保持哈希时的标识，才会写入完成标记。Qwen 和 VAE 只有在缺少必需文件，或者由下载器管理（非链接）的目录中缺少可选元数据文件时，才需要访问 Hub。

`--generalist-file` / `KAIROS_GENERALIST`（以 `KAIROS_CHECKPOINT` 作为后备）接受 native、portable 或 Hub 发布版本。所有版本都会用评测器的完整 SHA256 值校验；过时的发布版本会被拒绝。`--generalist-hub-file` / `KAIROS_GENERALIST_FILE` 用于在 Hub 仓库内选择文件路径，但不会绕过 SHA 校验。

## 版本与完整性策略

`scripts/models.lock.json` 固定了 Base 和共享辅助资源的版本以及完整文件的 SHA256 值。Generalist 的 Hub SHA 和文件大小与评测器当前的发布参考一致。其版本在在线解析之前保持为 null：工具会把 `main` 解析为一个不可变的 commit，并在下载前检查远端 LFS 标识。不匹配则停止下载。除非工具解析出的 Hub 版本确实向你的账号公开了这个导出文件，否则无法下载 Generalist；这种情况下请用确切的本地发布文件安装一次。本地文件不需要访问 Hub。回执会记录来源标识、解析出的版本（如有）以及安装后的 checkpoint 路径。Thor BF16 权重和 RC50 统计量属于另一个独立发布；其共享资源请使用 `--model auxiliary`。

每次调用都会完整读取文件并校验 SHA256，包括已存在的文件。仅凭文件时间戳，无法在所有受支持的文件系统上安全地证明内容未变。这会让重复调用增加本地读取时间（已安装的 Generalist profile 约 44 GB），但不会重复下载。不保留任何校验缓存。Qwen 的 `README.md`、`LICENSE` 和 `.gitattributes` 被标记为可选：在线获取时会下载并校验，在本地副本或仅含运行时文件的副本中可以缺失。本次运行下载的文件若校验失败会被删除，以便下次运行重新获取；已有的用户文件绝不会被删除。共享根目录带有进程锁，防止并发下载在公共资源上产生竞争。回执在成功后以原子方式替换。

```bash
python scripts/download_models.py --model base --plan
python scripts/download_models.py --model base --root /data/models --verify-only
```

`--plan` 不执行任何下载，也不写文件系统。`--verify-only` 总是完整读取文件做 SHA 校验，不访问网络，不创建链接，也不更新环境文件。这样无需再次进行大文件下载，即可显式地重新检查完整性。

Hub 客户端可以使用调用者常规的 HF 登录；`--anonymous` 会显式禁用 token。如果无法访问 Hub，请使用有权限的账号或确切的本地发布文件。不会记录任何访问 token。`--verify-only` 不会安装 Generalist，也不会运行其语义检查。如果已存在安装好的 checkpoint，它会校验该文件的 SHA256，而不是 Hub 副本。

进阶：`--manifest`（或 `KAIROS_MODELS_LOCK`）用于选择一个显式维护的替代 lock 文件。`KAIROS_GENERALIST_REPO` / `--generalist-repo` 可以选择镜像，但无法绕过内容 SHA 锁定。新的发布版本需要专门更新 lock 文件，并重新验证推理和归一化。

## 手动下载（可选）

手动执行 Hub 命令是统一工具之外的另一种方式，而不是额外的必需步骤。请使用 lock 文件中确切的仓库、版本和文件名；按上述目录结构放置文件，然后运行 `--verify-only`。不要把浮动版本的示例与固定版本的模型包混用。手动放置文件后，正常运行一次统一命令即可校验/复用已有文件并写出激活脚本。
