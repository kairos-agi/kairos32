# Pinned simulator setup

These pins and patches were compared with the actual simulator sources and
installed Python modules used by `launch_420k_6n.sh`. The upstream archives below
reconstruct all **23,561 recorded source/configuration files**.

| Source | Fixed upstream revision | Core runtime packages |
|---|---|---|
| LIBERO | `8f1084e3132a39270c3a13ebe37270a43ece2a01` | MuJoCo 2.3.7, robosuite 1.4.0 |
| LIBERO Plus | `4976dc30028e805ff8094b55501d532c48fec182` | Shares the LIBERO venv |
| RoboCasa50 | `756598a5be52e052339bb2d957426e39015c2afb` (`v0.2`) | MuJoCo 3.2.6, robosuite 1.5.1, NumPy 1.23.3 |
| RoboTwin | `bf44be51cf5717a5595ce59447f2cf5263d2aa95` | SAPIEN 3.0.0b1, mplib 0.2.1, PyTorch 2.4.1 |
| cuRobo | `v0.7.6` (archive SHA-256 pinned) | CUDA 12.6 build toolkit |

`sources.lock.json` contains archive URLs/checksums, per-file SHA-256 values,
verified wheel URLs/checksums, and the patches. `locks/` records every installed
package version for each of the four simulator venvs. Editable packages are
installed from the pinned sources.

## Install

Use **Linux x86_64, Python 3.10.19**, NVIDIA drivers with EGL/Vulkan support,
a C++ build toolchain and CUDA 12.6 (`nvcc`) for cuRobo. On Ubuntu, the system
libraries include `libegl1 libgl1 libglib2.0-0 libvulkan1 libmagickwand-dev`;
install build tools, `patch` and `ffmpeg` as well. CUDA is available from the
[NVIDIA archive](https://developer.nvidia.com/cuda-12-6-0-download-archive).
The model service uses its own environment (the repository requirements).

From the repository root:

```bash
export CUDA_HOME=/usr/local/cuda-12.6
python3 tools/closed_loop_benchmarks/simulators/setup.py \
  --env-root tools/closed_loop_benchmarks/env --install \
  --python /path/to/python3.10
```

Omit `--install` to fetch, patch and verify sources only. Existing source trees
are verified rather than overwritten; installing over an existing venv is refused.
Downloads are cached and checksum-checked. Package versions are installed without
re-resolving dependencies, then audited simulator wheels and local patches are
applied. Do not upgrade the shared LIBERO environment for LIBERO Plus.

Download the large scene/robot assets using the links in
[the evaluation guide](../../../docs/EVALUATION.md#download-simulator-environments-and-assets),
using the pinned source trees' download scripts. The Plus archive belongs under
`sources/LIBERO-plus/libero/libero/`; its root-prefix-safe extraction helper is
included as `configure_libero_plus.py` (set `KAIROS_BENCHMARK_ENV_ROOT` and place
`assets.zip` at `env/cache/libero-plus-assets.zip` before running it with the
LIBERO venv). The installer writes separate LIBERO/Plus configs with local paths.

After installation/assets:

```bash
python3 tools/closed_loop_benchmarks/simulators/setup.py \
  --env-root tools/closed_loop_benchmarks/env \
  --verify-only --verify-packages --verify-assets
```

The compressed asset inventory checks file presence/size and SHA-256 for static text,
XML, URDF and configuration files; meshes, textures and other binary assets are
checked by size.
RoboTwin deployment configs are checked against hash-verified templates rendered with the local root path;
the templates themselves retain their original SHA-256 checks. The asset audit can take several minutes on shared storage.
Known missing RoboCasa50 assets remain failures; see [release readiness](../../../docs/RELEASE_READINESS.md).

## Included local changes

- **RC50:** preserve the runtime's removal of the NumPy-version assertion and its
  `macros_private.py`; MuJoCo/robosuite checks remain. The lock still installs
  NumPy 1.23.3. Upstream README/license notices are preserved.
- **SAPIEN:** UTF-8 URDF/SRDF reads and corrected `.srdf` filename construction.
- **mplib:** preserve RoboTwin's planner change removing `collide` from the screw
  plan failure condition. This changes planner behavior and must not be omitted.
- No Python-source differences were found in robosuite 1.4.0/1.5.1 against the
  recorded official wheels, or in the other pinned simulator code above.

Patch application was tested against pristine downloaded sources/wheels; rebuilt
files match the recorded runtime SHA-256 values.

Upstream licenses remain in their downloads; licenses for the patched components
are copied in `licenses/`. No simulator assets or compiled wheels are redistributed.
