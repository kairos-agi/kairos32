English | [简体中文](LATENTS_zh.md)

# Latent actions for co-denoising

The released Kairos model was pre-trained with two switches that post-training should keep:

| Switch | What it does | What you need |
|---|---|---|
| **one-step video** | half of the time the future video is predicted from pure noise in one step, so inference needs no iterative video denoising | nothing; it is applied automatically |
| **latent-action co-denoising** | next to the robot actions (UAS-256), the model denoises *latent actions*: a 32-D code of the visual change between consecutive frames, computed by the CD-LAM latent action model. The two are denoised jointly at the same noise level; the actions attend to the latents | the latent actions of your videos, extracted exactly as in pre-training |

**We recommend extracting the latents and post-training with co-denoising**; this gives the best results.
For a quick start, **action-only post-training** (`CO_LATENT = None`, no extraction) switches co-denoising
off: training and inference use only the UAS actions (the post-trained checkpoint records this and the
policy follows it). It works, but the results are not optimal.

## 1. Get CD-LAM

CD-LAM is public (Apache-2.0): code https://github.com/yufanwei/CD-LAM, weights
https://huggingface.co/yufanwei/CD-LAM. Use exactly this file; other checkpoints give different latents.

```bash
hf download yufanwei/CD-LAM models/lam/model.pt \
    --revision 2a02c07f4f5d1b731e0cf4e4fa1b9767ed592c1f --local-dir checkpoints/CD-LAM
# models/lam/model.pt: 2,839,525,895 bytes, sha256 084f9b1ad1e09926c217a0fe7668e672f2e93b89314a4ff18eeed20b6b5cb6ee
```

The model code needed to run it (the latent action encoder, from NVIDIA DreamDojo) and the official
CD-LAM preprocessing are included in `kairos/latent/`; you do not need to install CD-LAM itself.

## 2. Extract latents for your dataset

```bash
python tools/extract_latents.py --root $KAIROS_DATA --camera observation.images.top \
    --cdlam-ckpt checkpoints/CD-LAM/models/lam/model.pt --out $KAIROS_DATA/kairos_latents
```

- `--camera`: the main camera (head / third-person view), **not** a wrist camera. Pre-training computed
  latents on the main view. Landscape videos only (CD-LAM center-crops to 4:3).
- One file per episode: `kairos_latents/episode_XXXXXX.npy`, float32 `[K, 32]` for a video of `K` frames,
  plus `manifest.json`. Row `i` is the latent of frame `i`:
  - up to 40 fps: row `i` encodes the frame pair (`i-1`, `i`); row 0 encodes (0, 0) and is never used;
  - above 40 fps: rows `2m-1` and `2m` encode (`2m-2`, `2m`); training uses only even rows.
- Speed: about 5 s per 300-frame episode on one A800 (FP32, deterministic). Run one process per GPU with
  `--num-shards 8 --shard-index $i`. Interrupted runs resume: finished episodes are skipped.
- If the dataset directory is read-only, write the latents elsewhere and point the config at them
  (`latent_dirs=[...]`, one folder per dataset root).

## 3. Normalization statistics

```bash
python tools/compute_latent_stats.py --latents $KAIROS_DATA/kairos_latents \
    --output $KAIROS_DATA/kairos_latents/latent_action_qstats.json
```

Per-dimension 1% / 99% quantiles over up to 5000 episodes (seed 42), at most 1000 tokens per episode,
row 0 excluded; the same recipe as the per-dataset statistics of pre-training. Latents are scaled to
[-1, 1] with these bounds and clipped.

## 4. Use them in post-training

In your config (already set up in `configs/posttrain/example_lerobot.py`):

```python
CO_LATENT = dict(
    subdir='kairos_latents',                       # or latent_dirs=['/path/a', ...], one per root
    stats_path='.../kairos_latents/latent_action_qstats.json',   # or one per root, or per root
                                                    # dict(default=path, episodes={index: path})
)
```

For a window that observes frame `t` and predicts actions for frames `t+1 … t+H`, the latents of the
same frames `t+1 … t+H` are the co-denoising targets (one latent token per action step, on the native
frame clock). Episodes without a latent file are trained without latents. Set `CO_LATENT = None` for
the quick action-only post-training (co-denoising off; results not optimal).

Inference does not need latents: the policy denoises the latent tokens from noise together with the
actions and returns only the actions. A checkpoint post-trained action-only predicts the actions alone.

## 5. Checking

```python
from mmengine.config import Config
from kairos.datasets import build_dataset
ds = build_dataset(Config.fromfile('configs/posttrain/my_robot.py').data.train)
print(sum(bool(ds[i]['co_latent_valid']) for i in range(0, len(ds), 100)) / len(range(0, len(ds), 100)))
```

This fraction should be close to 1. During training the log line of the loss contains `loss_co_latent`
whenever a batch has latents.
