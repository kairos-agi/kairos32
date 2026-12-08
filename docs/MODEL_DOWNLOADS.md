English | [简体中文](MODEL_DOWNLOADS_zh.md)

# Model downloads

Use `scripts/download_models.py` for model resources. The three groups are necessary model components,
not three competing download methods: a selected Kairos primary weight, Qwen3.5-9B, and Wan2.2 VAE.
The downloader requires Python 3.10+ and `huggingface_hub==1.8.0` for online access; plan and verification
modes do not import Torch or the Hub client.

## Select the intended use case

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

Base and Generalist share the same auxiliary directories. They do not download each other's primary
weight. Running both modes in the same root reuses the auxiliary files without downloading them again.
The existing `bash scripts/get_models.sh` remains a thin Generalist wrapper; callers may pass
`base`, `generalist`, or `auxiliary` as its first argument. Model download logic lives only in the Python tool.
`scripts/download_hf.py` remains the low-level API helper for simulator **asset** downloads.

## Storage, local files and activation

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

Equivalent environment variables are `KAIROS_PRETRAINED` (Base only), `KAIROS_GENERALIST`,
`KAIROS_TEXT_ENCODER`, and `KAIROS_VAE`. Local Base and auxiliary files are verified before creating symlinks. Generalist local sources are
passed directly to the release installer after verification, without replacing the Hub download cache;
original weights are read-only. Existing matching content is retained. Missing, corrupt, different-release
or broken-symlink files in the download root fail visibly rather than overwriting user data. (The Generalist
install location is different: as on main, a symlink there is replaced by the installed regular file; the file it
pointed to is not modified.) A missing file is never downloaded through a symbolic link at any level below
the download root (the root itself may be a link). Incomplete linked local directories
are never populated by downloading into the original shared model directory. Local overrides are published as
absolute symbolic links; a container that mounts only the root cannot follow them, so mount the sources too.

Generalist also writes `tools/closed_loop_benchmarks/env/models.env` for the existing evaluation launcher.
Base does not modify this file. The activation snippets clear the opposite primary-weight variable to
avoid unintentionally mixing Base and Generalist. Custom roots use `<root>/<profile>.env`.

## Generalist installation and release identity

The Generalist profile follows the current main branch's evaluator release, not the historical 449k
weight. Its Hub source is [`ACERobotics/Kairos3.2-WAM-14B-Generalist`](https://huggingface.co/ACERobotics/Kairos3.2-WAM-14B-Generalist). The Base profile retains its separately pinned Base revision. Generalist accepts only the
Hub/native/portable identities recorded in `tools/closed_loop_benchmarks/checkpoints/Generalist/reference.json`.

After source SHA verification, `scripts/install_eval_weight.py` installs a **regular file** at
`tools/closed_loop_benchmarks/checkpoints/Generalist/model.safetensors`, restoring pinned inference metadata
for Hub exports. The semantic binding is validated before writing `Generalist/.complete`. Environment files
point to the installed file; the original source is unchanged. This requires space for both the download
and installed copy. `--eval-weights-dir` / `KAIROS_EVAL_WEIGHTS_DIR` changes the install directory.
Without an explicit `--generalist-file`, an existing regular file at the install location is preferred as the source:
it is checked against the native/portable SHA256 and reused offline, so repeated `get_models.sh` / example runs
do not read the Hub copy or need Hub access for Generalist. The completion marker is written only if that file
still has the identity it had when hashed. Qwen and the VAE need Hub access only if a required file, or an
optional metadata file in a downloader-managed (non-linked) directory, is missing.

`--generalist-file` / `KAIROS_GENERALIST` (with `KAIROS_CHECKPOINT` as fallback) accepts a native, portable,
or Hub release. All are validated against the evaluator's full SHA256 values; obsolete releases are rejected.
`--generalist-hub-file` / `KAIROS_GENERALIST_FILE` selects a path within the Hub repository without bypassing SHA checks.

## Version and integrity policy

`scripts/models.lock.json` pins Base and shared auxiliary revisions and full file SHA256 values.
The Generalist Hub SHA and size match the evaluator's current release reference. Its revision remains null
until online resolution: the tool resolves `main` to an immutable commit and checks the remote LFS identity
before downloading. A mismatch stops the download. The tool cannot download Generalist unless the Hub revision it
resolves actually publishes this export to your account; otherwise install once from the exact local release file. Local files require no Hub access. A receipt records
source identity, resolved revision when available, and the installed checkpoint path.
The Thor BF16 weight and RC50 statistics are a separate release; use `--model auxiliary` for its shared assets.

Every invocation reads the complete files and verifies SHA256, including existing files. File timestamps
alone cannot safely prove content is unchanged on all supported filesystems. This adds local read time
on repeated invocations (about 44 GB for an installed Generalist profile), but does not repeat downloads.
No verification cache is kept. Qwen's `README.md`, `LICENSE` and `.gitattributes` are marked optional: they are
downloaded and checked when fetching online, and may be absent in a local or runtime-only copy. A file this run
downloaded that fails its check is removed so the next run fetches it again; existing user files are never removed. The shared root has a process lock to prevent
concurrent downloads from racing over common assets. Receipts are replaced atomically after success.

```bash
python scripts/download_models.py --model base --plan
python scripts/download_models.py --model base --root /data/models --verify-only
```

`--plan` performs no downloads or filesystem writes. `--verify-only` always reads the complete files for
SHA verification, does not access the network, create links or update environment files. This provides an
explicit integrity recheck without requiring large downloads again.

The Hub client can use the caller's normal HF login; `--anonymous` explicitly disables token use.
If Hub access is unavailable, use an authorized account or the exact local release file. No access tokens are recorded.
`--verify-only` does not install Generalist or run its semantic check. If an installed checkpoint exists it
verifies that file's SHA256 instead of the Hub copy.

Advanced: `--manifest` (or `KAIROS_MODELS_LOCK`) selects an explicitly maintained alternative lock.
`KAIROS_GENERALIST_REPO` / `--generalist-repo` can select a mirror but cannot bypass the content SHA lock.
New releases require a deliberate lock update and inference/normalization revalidation.

## Manual download (optional)

Manual Hub commands are an alternative to the unified tool, not extra mandatory steps. Use the exact
repository, revision and filename in the lock; place files in the layout above and run `--verify-only`.
Do not mix floating-revision examples with the pinned model bundle. After manual placement, a normal
run of the unified command verifies/reuses existing files and writes the activation snippets.
