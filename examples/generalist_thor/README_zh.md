[English](README.md) | 简体中文

# 在 NVIDIA Jetson Thor 上运行 Generalist 推理

使用 Generalist BF16 checkpoint 重放一个 RoboCasa50 厨房任务。RC7 已在运行 **JetPack 7.2**（`7.2-b187`）、**Jetson Linux 39.2.0** 和 Ubuntu 24.04.4 LTS 的 Jetson AGX Thor Developer Kit 上完成测试。RC7 容器提供 KRT 0.3.21（构建版本 `12cu130rc7`）、PyTorch 2.9.1、CUDA 13.0 和 cuDNN 9.23.2。下面的命令均在 Thor 上、于仓库根目录下运行。

## 1. 安装 Docker 并拉取运行时镜像

全新的 Thor 请使用 [NVIDIA JetPack 7.2 归档页面](https://developer.nvidia.com/embedded/jetpack/downloads/archive-7.2)中的 ISO。用下面的命令检查主机上的软件包版本。

```bash
dpkg-query -W nvidia-jetpack nvidia-l4t-core
# Tested: nvidia-jetpack 7.2-b187, nvidia-l4t-core 39.2.0-20260601141651
```

如果 Docker 已在运行，请检查 `sudo docker info --format '{{json .Runtimes}}'`。若输出中包含 `nvidia`，则跳过下面两个配置步骤，直接拉取镜像。若已安装 Docker 但缺少 NVIDIA 运行时，只需执行 toolkit 那一步。

<details>
<summary>在全新的 JetPack 7.2 主机上安装 Docker Engine</summary>

测试主机使用的是 Docker Engine 29.6.1。如果缺少 Docker 的 Ubuntu APT 仓库，请先添加。[Docker 安装指南](https://docs.docker.com/engine/install/ubuntu/#install-using-the-apt-repository)

```bash
sudo apt-get update
sudo apt-get install -y ca-certificates curl
sudo install -d -m 0755 /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc
echo 'deb [arch=arm64 signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu noble stable' | sudo tee /etc/apt/sources.list.d/docker.list >/dev/null
```

```bash
sudo apt-get update
docker_version='5:29.6.1-1~ubuntu.24.04~noble'
sudo apt-get install -y "docker-ce=$docker_version" "docker-ce-cli=$docker_version" \
  'containerd.io=2.2.5-1~ubuntu.24.04~noble'
sudo systemctl enable --now docker
```

</details>

<details>
<summary>为已安装的 Docker Engine 配置 NVIDIA 运行时</summary>

从 JetPack 7.2 仓库安装经过测试的 toolkit 版本。最后的重启可能会中断本主机上的其他容器。在共享的 Thor 上，执行这些命令前请先协调好维护窗口。[Docker 守护进程重启行为](https://docs.docker.com/engine/daemon/live-restore/)

```bash
sudo apt-get update
toolkit_version='1.19.1-1'
sudo apt-get install -y 'nvidia-container=7.2-b187' \
  "nvidia-container-toolkit=$toolkit_version" "nvidia-container-toolkit-base=$toolkit_version" \
  "libnvidia-container1=$toolkit_version" "libnvidia-container-tools=$toolkit_version"
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
sudo docker info --format '{{json .Runtimes}}'
```

</details>

**在 Thor 上拉取 RC7 镜像。** 请使用具有 Docker 权限的账户，或在 Docker 命令前加上 `sudo`。

```bash
image=ghcr.io/kairos-agi/kairos32/kairos-generalist-thor:rc50-cu130-rc7
docker pull "$image"
```

该版本同时提供 `:RC7` 标签。

## 2. 下载并放置模型

在本地存储上选择一个绝对路径目录来存放权重。请按模型发布时的方式，将 checkpoint 与其 RC50 状态和动作归一化文件放在一起。Thor 使用的 **BF16** checkpoint 与下载器的 **Generalist** 配置是分开的；auxiliary 模式有意不下载任何一个主权重。

```text
checkpoints/
  Qwen3.5-9B/
  Wan2.2-TI2V-5B/Wan2.2_VAE.pth
  generalist/
    step-402000-ema0999.safetensors
    rc50_actiongoal.json
```

在主机上使用安装了 `huggingface_hub==1.8.0` 的 Python 环境。用统一下载器只下载共享的辅助模型，然后将你的 **BF16 RC50** checkpoint 及其 `rc50_actiongoal.json` 放入同一个子目录。[模型下载指南](../../docs/MODEL_DOWNLOADS_zh.md)

```bash
model_dir="$PWD/checkpoints"   # any absolute directory; it is mounted at /models below
mkdir -p "$model_dir/generalist"
python scripts/download_models.py --model auxiliary --root "$model_dir"
checkpoint=generalist/step-402000-ema0999.safetensors
# For an existing checkpoint under model_dir, set checkpoint to its relative path.
echo "a86234319652c500262e2135d537aae0b639e12637ffe3cea743ef1af67b0389  $model_dir/$checkpoint" | sha256sum --check
echo "c740549c98101a2ba9e883a2f1957ad3aa091ee5a1d61db6ef89dadbd7df7c2a  $(dirname "$model_dir/$checkpoint")/rc50_actiongoal.json" | sha256sum --check
echo "20eb789667fa5e60e7516bf509512f6cb61f01b0aa0695eadaea930c13892b36  $model_dir/Wan2.2-TI2V-5B/Wan2.2_VAE.pth" | sha256sum --check
```

主机目录 `model_dir` 会被挂载到 `/models`。例如，如果你的 checkpoint 位于 `/data/models/run/step-402000-ema0999.safetensors`，则设置 `model_dir=/data/models`、`checkpoint=run/step-402000-ema0999.safetensors`。编码器和 VAE 的路径也要相对于同一个挂载点传入。运行下载器时不要设置 `KAIROS_TEXT_ENCODER` 和 `KAIROS_VAE`：本地覆盖路径会以指向其原始位置的符号链接形式发布，而容器无法跟随这些链接。

## 3. 运行一个任务

重放录制好的 **close the microwave door**（关上微波炉门）任务。以只读方式挂载第 2 步中的模型目录。镜像在 `/opt/generalist_thor` 中自带重放脚本和观测数据。[原始 RoboCasa 发布版本](https://github.com/robocasa/robocasa/releases/tag/v0.2)

```bash
docker run -d --name generalist-thor-rc7 --runtime nvidia --network none \
  --mount "type=bind,src=$model_dir,dst=/models,readonly" \
  --entrypoint sleep "$image" infinity
```

之后再次运行时，如果容器已停止，用 `docker start generalist-thor-rc7` 启动同一个容器即可。

**缓存为空时，首次预测请预留几分钟。** 示例会在开始加载模型、运行首次预测以及完成该预测时向 stderr 打印进度。KRT 会按需构建 VAE TensorRT 引擎、选择 GEMM 内核并编译公开的 Triton 内核。每个新进程还需要加载权重并捕获 CUDA Graphs。报告的推理延迟是在预热之后测得的。

```bash
docker exec generalist-thor-rc7 python3 /opt/generalist_thor/replay.py \
  --checkpoint "/models/$checkpoint" \
  --text-encoder /models/Qwen3.5-9B --vae /models/Wan2.2-TI2V-5B/Wan2.2_VAE.pth \
  --output /tmp/generalist.npz
```

结果包含 11 个形状为 `(36, 256)` 的动作块，任务结束前的每个观测各对应一个。若要将结果保存到主机，运行 `docker cp generalist-thor-rc7:/tmp/generalist.npz .`。

### 图像与提示词限制

视觉编码器接收**一张 672 × 224 的 RGB 图像**。将三个 224 × 224 的相机视角按左、右、腕部的顺序横向拼接。该图像贡献 **147 个视觉 token**（空间合并后为 7 × 21）。

在缓存的系统前缀之后，模型共有 **256 个上下文槽位**。图像占用 147 个，固定的本体描述和对话格式占用 61 个，机器人状态占用 1 个。因此在使用所提供的模板和分词器时，留给任务指令的是 **47 个 token**。请统计指令加入格式化提示词后新增的 token 数。例如，`close the microwave door` 新增四个 token，剩余 43 个可用。

KRT 会对有效输入做填充后再执行。需要 257 个槽位的输入会抛出 `ValueError: Qwen prompt needs 257 context slots, configured 256`，并提示缩短指令。你可以在同一个策略实例上重试。

<details>
<summary>检查 GPU 访问或运行单个观测</summary>

该命令会打印 GPU 名称，以及容器内的 CUDA 和 cuDNN 版本。

```bash
docker exec generalist-thor-rc7 python3 -c \
  'import torch; print(torch.cuda.get_device_name(), torch.version.cuda, torch.backends.cudnn.version())'
```

若要处理单个观测，请准备一张**宽 672 像素 × 高 224 像素**的 RGB PNG，将左、右、腕部视角横向拼接。在 `request.json` 中，将 `prompt` 设为任务指令，将 `state_uas` 设为由 256 个以物理单位表示的有限数值组成的数组，并可选地将 `seed` 设为一个整数。该命令会打印一个包含预测 `action_uas` 的 JSON 对象。

```bash
docker cp observation.png generalist-thor-rc7:/tmp/observation.png
docker cp request.json generalist-thor-rc7:/tmp/request.json
docker exec generalist-thor-rc7 python3 /opt/generalist_thor/run.py \
  --checkpoint "/models/$checkpoint" --stats "$(dirname "/models/$checkpoint")/rc50_actiongoal.json" \
  --text-encoder /models/Qwen3.5-9B --vae /models/Wan2.2-TI2V-5B/Wan2.2_VAE.pth \
  --image /tmp/observation.png --request /tmp/request.json
```

对于已经加载好 `ThorPolicy` 的在线调用方，调用 `model.predict(rgb, state_uas, format_prompt(instruction), seed=seed)`。

</details>

### 复现 KRT 测量结果

下面的命令使用默认设置，复现仓库基准表中的 RC7 测量结果。

<details>
<summary>匹配基准测试主机的设置（重放时可选）</summary>

在主机上运行这些检查。测试用 Thor 报告的模式为 `0`（MAXN），GPU 地址为 `0000:01:00.0`。请使用你自己的 NVIDIA 驱动报告的 GPU 地址。

```bash
nvpmodel -q
sudo jetson_clocks --show
ls /proc/driver/nvidia/gpus
gpu_bdf=0000:01:00.0  # Replace with your Thor GPU's address.
cat "/sys/bus/pci/devices/$gpu_bdf/power/control"
```

若要匹配测量结果，请在专门的基准测试时段内应用以下设置。这些设置会影响整个主机，并可能增加功耗。PCI 设置会让该 GPU 在两次调用之间保持唤醒。[NVIDIA Thor 功耗与时钟控制](https://docs.nvidia.com/jetson/archives/r39.2/DeveloperGuide/SD/PlatformPowerAndPerformance/JetsonThor.html)

```bash
sudo nvpmodel -m 0
sudo jetson_clocks
if test -n "$gpu_bdf" && test -d "/proc/driver/nvidia/gpus/$gpu_bdf"; then
  printf '%s\n' on | sudo tee "/sys/bus/pci/devices/$gpu_bdf/power/control"
fi
```

</details>

先运行一次重放以填充缓存，然后在同一个容器中运行本基准测试。它使用随附 episode（回合）的第 0 帧和 seed 195。经过五次预热调用后，测量三批、每批十次预测，计时范围从解码后的观测开始，到动作回到 CPU 为止。延迟和内存使用全部三批的数据，GPU 利用率使用最后一批。系统内存占用包含 Thor 上其他进程所占的内存。运行时请让其他 GPU 负载保持空闲。

<details>
<summary>显示基准测试命令</summary>

```bash
docker exec -i --workdir /opt/generalist_thor generalist-thor-rc7 python3 - "/models/$checkpoint" <<'PY'
import ctypes as C
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from threading import Event
from time import perf_counter

import numpy as np
import torch
from policy import ThorPolicy, format_prompt

torch.set_num_threads(4)
with np.load("/opt/generalist_thor/close_microwave.npz") as episode:
    rgb, state = episode["rgb"][0], episode["state_uas"][0]
    prompt = format_prompt(str(episode["prompt"]))
checkpoint = Path(sys.argv[1])
print("Loading the model and preparing KRT caches.", file=sys.stderr, flush=True)
model = ThorPolicy(checkpoint, checkpoint.with_name("rc50_actiongoal.json"),
                   "/models/Qwen3.5-9B", "/models/Wan2.2-TI2V-5B/Wan2.2_VAE.pth", "/cache")

def predict():
    model.predict(rgb, state, prompt, seed=195)
    torch.cuda.synchronize()

for step in range(1, 6):
    print(f"Warm-up {step}/5", file=sys.stderr, flush=True)
    predict()

nvml = C.CDLL("libnvidia-ml.so.1")
def check_nvml(status):
    if status:
        raise RuntimeError(f"NVML returned error {status}")

device = C.c_void_p()
check_nvml(nvml.nvmlInit_v2())
check_nvml(nvml.nvmlDeviceGetHandleByIndex_v2(0, C.byref(device)))
done, samples = Event(), []

def sample():
    rates = (C.c_uint * 2)()
    while not done.is_set():
        check_nvml(nvml.nvmlDeviceGetUtilizationRates(device, C.byref(rates)))
        ram = {line.split(":")[0]: int(line.split()[1])
               for line in Path("/proc/meminfo").read_text().splitlines()
               if line.startswith(("MemTotal:", "MemAvailable:"))}
        samples.append((perf_counter(), rates[0], torch.cuda.memory_allocated() / 2**30,
                        (ram["MemTotal"] - ram["MemAvailable"]) / 2**20))
        done.wait(0.1)

times, intervals = [], []
print("Warm-up complete. Timing three batches of ten predictions.", file=sys.stderr, flush=True)
with ThreadPoolExecutor(max_workers=1) as pool:
    monitor = pool.submit(sample)
    try:
        for batch in range(3):
            begin = perf_counter()
            for _ in range(10):
                start = perf_counter()
                predict()
                times.append((perf_counter() - start) * 1000)
            intervals.append((begin, perf_counter()))
    finally:
        done.set()
        try:
            monitor.result()
        finally:
            nvml.nvmlShutdown()

measured = [row[1:] for row in samples if any(begin <= row[0] <= end for begin, end in intervals)]
if not measured:
    raise RuntimeError("No GPU or memory samples during the timed calls")
_, alloc, ram = np.array(measured).T
begin, end = intervals[-1]
gpu = [row[1] for row in samples if begin <= row[0] <= end]
if not gpu:
    raise RuntimeError("No GPU samples during the final batch")
print(f"Latency mean / P90: {np.mean(times):.2f} / {np.percentile(times, 90):.2f} ms")
print(f"GPU utilization: {np.mean(gpu):.1f}%, median GPU allocation: {np.median(alloc):.2f} GiB")
print(f"Median system RAM: {np.median(ram):.2f} GiB")
PY
```

</details>

## 4. 在同一个容器中切换 checkpoint

将每个消融 checkpoint 与其 `rc50_actiongoal.json` 一起放在挂载的模型目录下。更改 checkpoint 路径的同时也会选定对应的归一化文件。下面的示例使用原始发布的目录结构运行 exp2。

```bash
setting=exp2_no_onevideo
checkpoint="20261129_deploy_bf16_ablation/$setting/abl_${setting}_rc50post_step40000_ema_bf16.safetensors"
docker exec generalist-thor-rc7 python3 /opt/generalist_thor/replay.py \
  --checkpoint "/models/$checkpoint" \
  --text-encoder /models/Qwen3.5-9B --vae /models/Wan2.2-TI2V-5B/Wan2.2_VAE.pth \
  --output "/tmp/$setting.npz"
```

支持的设置为 `exp1_full`、`exp2_no_onevideo`、`exp3_no_co`、`exp5_shared` 和 `exp6_separate`。每次调用都会加载各自的 DiT 权重，从 checkpoint 元数据中读取架构，校验归一化文件的校验和，并捕获各自的 CUDA Graphs。对连续的观测复用同一个进程，可以避免每个观测都付出模型加载和图捕获的开销。

六个 checkpoint 共享 Qwen 和 VAE 资源。KRT 将编码器包（bundle）和文本 GEMM 选择存储在 `/cache` 中。公开的 Flash Linear Attention 内核使用 `/root/.triton` 中的 Triton 缓存。停止并重启该容器后，两个缓存都会保留。切换 DiT checkpoint 时请保持编码器路径不变。如果替换了编码器文件，请更新其修改时间或使用带版本号的路径，以便 KRT 重新构建编码器包。

推理结束后，使用 `docker stop generalist-thor-rc7` 停止容器。
