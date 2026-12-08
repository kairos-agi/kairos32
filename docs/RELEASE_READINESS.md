English | [简体中文](RELEASE_READINESS_zh.md)

# Installation and release readiness

## Supported model environment

The documented target is Linux x86_64, Python 3.10, Torch 2.6.0 with CUDA 12.6.
Use `scripts/setup_env.sh` for the full setup, or the Base-only recipe in the README.
Both now use `scripts/install_apex.sh`: NVIDIA Apex is pinned to
`4db540366dd9e3c1545825550685f630e3efbe01` and its normalization module receives a
content-checked Python compatibility patch. It changes builtin generic annotations to
`typing.List` / `typing.Tuple` and selects Apex's existing native CUDA autograd wrapper
on Torch 2.6. It does not replace RMSNorm with a CPU implementation or alter native libraries.
This is an explicit local compatibility change, not an unmodified upstream install.

An earlier build at this pin failed to import under Torch 2.6 due to its annotations;
custom_op RMSNorm also intermittently crashed in combined checks. The same Python adaptations
passed subsequent CUDA checks. Full clean installation and inference still need to be verified
for the final release artifact; a successful import alone is not a model acceptance result.
Do not use this inference compatibility recipe as evidence of training/backward support.

`KAIROS_MODEL_PYTHON` forwards to the original interpreter path, preserving its virtual environment.
Hub downloads use that model environment's public `huggingface_hub` API, so a global `hf` executable
is not required. The frozen simulator package locks are kept unchanged.

## Assets

RoboTwin downloads `background_texture.zip`, `embodiments.zip`, and `objects.zip` using the model
Hub client, validates archive paths, extracts them, and generates configuration from pinned templates.
Both `${ASSETS_PATH}` and `$ASSETS_PATH` represent the **RoboTwin repository root**.
The six generated configs are compared with the validated templates rendered at the local root;
static files and templates still use the published inventory checksums.

RoboCasa50 downloads all five groups in the pinned upstream registry, including `aigen_objs`.
It does not use an unbounded `yes` pipeline. Downloads fail with their real exit status and
cached valid archives are retained for recovery. Unsupported HTTP Range requests restart from zero;
completed partial downloads can be promoted without fetching again. RoboCasa and RoboTwin discard
a corrupt task-owned ZIP cache and retry its download once; repeated corruption remains an error.
Unsafe archive paths are rejected without retry. Complete inventory validation follows extraction.
The same path-aware validation is used by `simulators/setup.py --verify-assets`.

**Unresolved asset delivery:** after all published archives were downloaded, RoboCasa50
still lacked the same 56 inventory entries: 3 metadata files, 51 empty XMLs, and 2 nonempty XMLs.
The publisher must provide the files/generation steps or establish that specific entries should
be removed from the reference inventory. The installer continues to fail on missing entries.
In particular, the following two files cannot be replaced with empty placeholders:

- `robocasa/models/assets/objects/objaverse/bottled_drink/bottled_drink_4/1779437518_825926_970224.xml`
- `robocasa/models/assets/objects/objaverse/eggplant/eggplant_3/1791724905_0136955_3865748.xml`

The one-click asset script writes the full missing/different list to
`tools/closed_loop_benchmarks/env/cache/<benchmark>-asset-verification.json`.

## Results and references

- The Base example writes predictions and metrics before returning a nonzero status when comparison fails.
- Simulation summaries tolerate an absent full reference (`full: null`) and legacy TODO placeholders.
- Simulation `comparison_with_expected.passed` remains `null`: the published reference currently has no
  explicit acceptance tolerance or per-job manifest. Exit 0 means summarization succeeded, not that the
  policy passed a success-rate criterion. `status` distinguishes `reference_unavailable` and `not_evaluated`.
- Each quick input list now follows the pinned cost-balanced scheduler. The evaluator, tasks, seeds,
  checkpoint schema, normalization and sampling parameters are unchanged.

The publisher still needs to provide full benchmark results, per-job reference manifests and a
small-example acceptance rule before automatic policy-quality acceptance can be enabled.

## Publication decisions still needed

1. Confirm anonymous/public or gated access for each model and publish the exact download revision/hash.
2. Confirm the official policy leaderboard names, scores, comparison protocol and evidence links.
3. Resolve the 56 asset entries above without weakening checks for unrelated files.
4. Supply simulation tolerances and per-job references; do not infer them from the existing quick totals.
5. Fill the planned Thor hardware/workload, measurements, real-time target, image and reproduction links.
6. Decide whether the unfinished comparison gallery columns should be populated or hidden at launch.

No missing score, asset, tolerance or measurement is synthesized by these workflow fixes.
