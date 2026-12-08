English | [简体中文](README_zh.md)

# RoboCasa50 (RLDX kitchen)

From the repository root, copy [`scripts/eval-Generalist.env.example`](../../scripts/eval-Generalist.env.example) outside Git, edit the absolute paths, then run:

```bash
source /path/to/your/eval.env
python3 scripts/check_eval_assets.py --full  # once for immutable model assets
python3 scripts/check_rc50_sources.py "$RLDX_ROOT" --assets
bash examples/robocasa50/run.sh --plan
bash examples/robocasa50/run.sh
```

`KAIROS_EVAL_RUNTIME` selects an existing Linux deployment; the example skips installers and model downloads. The checkout and its cache/results must be writable. Weights, runtime and kitchen assets can be on separate mounts. The checkpoint directory needs `Generalist/.complete` containing `Generalist`. For a Hub `model.safetensors`, **prepare it first** as described in [Evaluation](../../docs/EVALUATION.md#external-weights-and-environments). Merely renaming it drops the training-time inference switches.

To build a kitchen environment instead of supplying one, on a Linux machine with Git, uv, working NVIDIA EGL and asset download access run `bash scripts/setup_rc50_kitchen.sh /new/path/RLDX-1`. The destination must not already exist. It uses the upstream installer for the pinned simulator and kitchen assets, applies the reference rollout change, then checks eight files against the reference. Set the two paths printed on success. Network steps are retried, the pip index configured for `pip` (e.g. a cluster mirror) is passed to uv unless `UV_DEFAULT_INDEX` is set, and the flash-attn source build is skipped because the kitchen client never loads it (`INSTALL_FLASH_ATTN=1` restores it). When the evaluator runtime is installed, its EGL setup (`evaluation.graphics_bootstrap`) is applied before the upstream render check, as in the RC50 launcher. To reuse an existing kitchen checkout, point `RLDX_ROOT` at it and run the check above; when `RLDX_SIM_PYTHON` is unset the evaluator uses `$(dirname "$RLDX_ROOT")/envs/kitchen/bin/python`.

For one GPU, use `bash examples/robocasa50/run.sh --gpus 0`. This runs the same eight logical shards sequentially. For the RLDX reference episode, use `bash examples/robocasa50/run.sh --quick 1 --gpus 0 --workers-per-gpu 1` with the same RLDX runtime. It runs PnPCounterToSink episode 36, seed 231, layout/style 2/2, with the original 720-step cap; it does not contribute to the RLDX score.

The full protocol defaults to eight GPUs, 24 tasks, five lanes and ten episodes per lane. Predict 36 actions, execute 24, use seed 42 and the pinned 0.85% jitter statistics. A report requires all 1,200 episode receipts. `output/result.json` summarizes this run; historical quick references are from a different protocol.
