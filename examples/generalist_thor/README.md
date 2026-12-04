# Generalist inference on NVIDIA Jetson Thor

Replay a RoboCasa50 kitchen task with the Generalist BF16 checkpoint. RC6 was tested on a Jetson AGX Thor Developer Kit running **JetPack 7.2** (`7.2-b187`), **Jetson Linux 39.2.0** and Ubuntu 24.04.4 LTS. The RC6 container supplies KRT, PyTorch 2.9.1, CUDA 13.0 and cuDNN 9.23.2. Run the commands below on the Thor from the repository root.

## 1. Install Docker and pull the runtime image

For a new Thor, use the ISO in the [NVIDIA JetPack 7.2 archive](https://developer.nvidia.com/embedded/jetpack/downloads/archive-7.2). Check the host package versions with the following command.

```bash
dpkg-query -W nvidia-jetpack nvidia-l4t-core
# Tested: nvidia-jetpack 7.2-b187, nvidia-l4t-core 39.2.0-20260601141651
```

If Docker is already running, check `sudo docker info --format '{{json .Runtimes}}'`. If it lists `nvidia`, skip both setup steps and pull the image. If Docker is installed and the NVIDIA runtime is missing, use only the toolkit step.

<details>
<summary>Install Docker Engine on a new JetPack 7.2 host</summary>

The test host used Docker Engine 29.6.1. Add Docker's Ubuntu APT repository if it is missing. [Docker installation guide](https://docs.docker.com/engine/install/ubuntu/#install-using-the-apt-repository)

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
<summary>Configure the NVIDIA runtime for an installed Docker Engine</summary>

Install the tested toolkit from the JetPack 7.2 repository. The final restart can interrupt other containers on this host. On a shared Thor, coordinate a maintenance window before applying these commands. [Docker daemon restart behavior](https://docs.docker.com/engine/daemon/live-restore/)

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

**Pull the public RC6 image on the Thor.** Anyone can pull it without signing in to GitHub. Use an account with Docker access, or prefix Docker commands with `sudo`.

```bash
image=ghcr.io/castor9559/kairos-model/kairos-generalist-thor:rc50-cu130-rc6
docker pull "$image"
```

The release digest printed by Docker is `sha256:83cb7c09c7a3631b6e5249f38ef8b99ab5970e3dadbaafbd4497edaeddf5e3bd`.

## 2. Download and locate the models

Choose an absolute directory on local storage for the weights. Keep the checkpoint and its RC50 state and action normalization file together as supplied by the model release. The Thor **BF16** checkpoint is separate from the downloader’s **Generalist** profile; auxiliary mode deliberately downloads neither primary weight.

```text
checkpoints/
  Qwen3.5-9B/
  Wan2.2-TI2V-5B/Wan2.2_VAE.pth
  generalist/
    step-402000-ema0999.safetensors
    rc50_actiongoal.json
```

Use a Python environment with `huggingface_hub==1.8.0` on the host. Download only the shared auxiliary models with the unified downloader, then place your **BF16 RC50** checkpoint and its `rc50_actiongoal.json` in the same subdirectory. [Model download guide](../../docs/MODEL_DOWNLOADS.md)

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

The host directory `model_dir` is mounted at `/models`. For example, if your checkpoint is at `/data/models/run/step-402000-ema0999.safetensors`, set `model_dir=/data/models` and `checkpoint=run/step-402000-ema0999.safetensors`. Pass encoder and VAE paths relative to that same mount. Run the downloader with `KAIROS_TEXT_ENCODER` and `KAIROS_VAE` unset: local overrides are published as symbolic links to their original location, which the container cannot follow.

## 3. Run one task

Replay the recorded **close the microwave door** task. From the repository root, create the container once with two read-only directories. `/models` provides the weights and normalization file from step 2. `/example` provides the replay script and recorded observations. [Original RoboCasa release](https://github.com/robocasa/robocasa/releases/tag/v0.2)

```bash
docker run -d --name generalist-thor --runtime nvidia --network none \
  --mount "type=bind,src=$model_dir,dst=/models,readonly" \
  --mount "type=bind,src=$PWD/examples/generalist_thor,dst=/example,readonly" \
  --entrypoint sleep "$image" infinity
```

The commands below use the example policy mounted at `/example/policy.py` and the KRT backend installed in RC6. On later runs, start the same container with `docker start generalist-thor` if it is stopped.

**Allow several minutes for the first prediction with empty caches.** The example prints progress to stderr when it starts loading the model, runs the first prediction and finishes that prediction. KRT builds the VAE TensorRT engine, selects GEMM kernels and compiles public Triton kernels as needed. Each new process also loads the weights and captures CUDA Graphs. The reported inference latency is measured after warm-up.

```bash
docker exec generalist-thor python3 /example/replay.py \
  --checkpoint "/models/$checkpoint" \
  --text-encoder /models/Qwen3.5-9B --vae /models/Wan2.2-TI2V-5B/Wan2.2_VAE.pth \
  --output /tmp/generalist.npz
```

The result contains 11 action chunks of shape `(36, 256)`, one for each observation before the task ends. To save the result on the host, run `docker cp generalist-thor:/tmp/generalist.npz .`.

### Image and prompt limits

For each observation, the vision encoder takes **one 672 × 224 RGB image**. Place the three 224 × 224 camera views side by side in left, right, wrist order. The image contributes **147 visual tokens** (7 × 21 after spatial merging).

After the cached system prefix, the model has **256 context slots**. The image uses 147 slots, the fixed embodiment description and chat formatting use 61, and the robot state uses one. This leaves **47 tokens for the task instruction** with the supplied template and tokenizer. Count the tokens the instruction adds to the formatted prompt. For example, `close the microwave door` adds four tokens and leaves 43 available.

KRT pads valid inputs for execution. An input that needs 257 slots raises `ValueError: Qwen prompt needs 257 context slots, configured 256` with a hint to shorten the instruction. You can retry on the same policy instance.

<details>
<summary>Check GPU access or run a single observation</summary>

This command prints the GPU name and the container’s CUDA and cuDNN versions.

```bash
docker exec generalist-thor python3 -c \
  'import torch; print(torch.cuda.get_device_name(), torch.version.cuda, torch.backends.cudnn.version())'
```

For a single observation, prepare an RGB PNG **672 pixels wide × 224 high**, with the left, right and wrist views side by side. In `request.json`, set `prompt` to the task instruction, `state_uas` to an array of 256 finite numbers in physical units, and optionally `seed` to an integer. The command prints a JSON object with the predicted `action_uas`.

```bash
docker cp observation.png generalist-thor:/tmp/observation.png
docker cp request.json generalist-thor:/tmp/request.json
docker exec generalist-thor python3 /example/run.py \
  --checkpoint "/models/$checkpoint" --stats "$(dirname "/models/$checkpoint")/rc50_actiongoal.json" \
  --text-encoder /models/Qwen3.5-9B --vae /models/Wan2.2-TI2V-5B/Wan2.2_VAE.pth \
  --image /tmp/observation.png --request /tmp/request.json
```

For a live caller with an already loaded `ThorPolicy`, call `model.predict(rgb, state_uas, format_prompt(instruction), seed=seed)`.

</details>

### Reproduce the KRT measurements

The reported **159.04 ms** is the mean for the Generalist on the test Thor with MAXN, clocks locked and PCI runtime suspend disabled for the GPU. The run reused a built VAE engine, saved GEMM selections and the public Triton cache. A fresh container builds its own caches on first use.

<details>
<summary>Match the benchmark host settings (optional for replay)</summary>

Run these checks on the host. The test Thor reported mode `0` (MAXN) and GPU address `0000:01:00.0`. Use the GPU address reported by your own NVIDIA driver.

```bash
nvpmodel -q
sudo jetson_clocks --show
ls /proc/driver/nvidia/gpus
gpu_bdf=0000:01:00.0  # Replace with your Thor GPU's address.
cat "/sys/bus/pci/devices/$gpu_bdf/power/control"
```

To match the measurements, apply the following settings during a dedicated benchmark session. They affect the whole host and can increase power use. The PCI setting keeps this GPU awake between calls. [NVIDIA Thor power and clock controls](https://docs.nvidia.com/jetson/archives/r39.2/DeveloperGuide/SD/PlatformPowerAndPerformance/JetsonThor.html)

```bash
sudo nvpmodel -m 0
sudo jetson_clocks
if test -n "$gpu_bdf" && test -d "/proc/driver/nvidia/gpus/$gpu_bdf"; then
  printf '%s\n' on | sudo tee "/sys/bus/pci/devices/$gpu_bdf/power/control"
fi
```

</details>

Run the replay once to populate the caches, then use the same container for this benchmark. It uses frame 0 of the bundled episode and seed 195, loads the model once and warms it up with five calls. It measures the following 10 calls, from the decoded observation to actions on the CPU. System RAM includes other processes on the Thor. Run with other GPU workloads idle.

<details>
<summary>Show the benchmark command</summary>

```bash
docker exec -i --workdir /example generalist-thor python3 - "/models/$checkpoint" <<'PY'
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
with np.load("/example/close_microwave.npz") as episode:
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

times = []
print("Warm-up complete. Timing 10 predictions.", file=sys.stderr, flush=True)
with ThreadPoolExecutor(max_workers=1) as pool:
    monitor = pool.submit(sample)
    try:
        begin = perf_counter()
        for _ in range(10):
            start = perf_counter()
            predict()
            times.append((perf_counter() - start) * 1000)
        end = perf_counter()
    finally:
        done.set()
        try:
            monitor.result()
        finally:
            nvml.nvmlShutdown()

measured = [row[1:] for row in samples if begin <= row[0] <= end]
if not measured:
    raise RuntimeError("No GPU or memory samples during the timed calls")
gpu, alloc, ram = np.array(measured).T
print(f"Latency mean / P90: {np.mean(times):.2f} / {np.percentile(times, 90):.2f} ms")
print(f"GPU utilization: {gpu.mean():.1f}%, median GPU allocation: {np.median(alloc):.2f} GiB")
print(f"Median system RAM: {np.median(ram):.2f} GiB")
PY
```

</details>

## 4. Switch checkpoints in the same container

Keep each ablation checkpoint and its `rc50_actiongoal.json` together under the mounted model directory. Changing the checkpoint path also selects its normalization file. The following example runs exp2 with the original release directory layout.

```bash
setting=exp2_no_onevideo
checkpoint="20261129_deploy_bf16_ablation/$setting/abl_${setting}_rc50post_step40000_ema_bf16.safetensors"
docker exec generalist-thor python3 /example/replay.py \
  --checkpoint "/models/$checkpoint" \
  --text-encoder /models/Qwen3.5-9B --vae /models/Wan2.2-TI2V-5B/Wan2.2_VAE.pth \
  --output "/tmp/$setting.npz"
```

The supported settings are `exp1_full`, `exp2_no_onevideo`, `exp3_no_co`, `exp5_shared` and `exp6_separate`. Each invocation loads its own DiT weights, reads its architecture from checkpoint metadata, checks the normalization checksum and captures its own CUDA Graphs. Reusing a process for successive observations avoids paying model load and graph capture per observation.

The six checkpoints share the Qwen and VAE assets. KRT stores encoder bundles and text GEMM selections in `/cache`. Public Flash Linear Attention kernels use the Triton cache in `/root/.triton`. Both caches persist when you stop and restart this container. Keep the encoder paths stable when switching DiT checkpoints. If you replace encoder files, update their modification times or use a versioned path so KRT rebuilds the bundle.

After inference finishes, use `docker stop generalist-thor` to stop the container.
