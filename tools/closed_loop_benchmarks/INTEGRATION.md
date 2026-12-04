# Closed-loop benchmark integration

Entry: `bash tools/closed_loop_benchmarks/launch.sh` (8 nodes × 8 GPUs).
The default checkpoint is step-420000 EMA 0.999 of the benchmark model.
Prediction/execution: LIBERO 36/16, LIBERO Plus 36/16, RoboCasa50 36/24,
RoboTwin 64/40; five denoising steps.

The model loader uses native `kairos.inference.policy.build_model`, explicit
benchmark heads/input encoders and strict loading. Prompt, resize, geometry and
normalization helpers are native repository modules. No external training code,
import router or runtime model patch is used. Legacy checkpoint
metadata keys are supported as file-format compatibility only.

Matching configs, contracts and normalization files are bundled in `checkpoints/420k`.
Weights, VAE/text encoder, Python/CUDA environments and simulator assets are
downloaded and provisioned separately. Set `KAIROS_CHECKPOINT`,
`KAIROS_VAE` and `KAIROS_TEXT_ENCODER` for relocated assets.

Before launching at a new location:

```bash
python3 tools/closed_loop_benchmarks/prepare_deployment.py
(cd tools/closed_loop_benchmarks && shasum -a 256 -c SHA256SUMS)
```

Source manifests verify native model modules as well as evaluator code. Changed
code produces a different service identity; historical result directories cannot
be silently reused as equivalent runs. See [EVALUATION.md](../../docs/EVALUATION.md)
for dependencies, assets and launch instructions.
