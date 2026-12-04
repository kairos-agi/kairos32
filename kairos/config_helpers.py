# SPDX-License-Identifier: Apache-2.0
"""Helpers used by post-training configs."""
from __future__ import annotations

import os


def apply_pretrained_switches(pipeline: dict, data_train: dict, checkpoint: str, verbose: bool = True) -> dict:
    """Post-train in the mode the initial checkpoint was trained in.

    The checkpoint records its model switches in its safetensors metadata
    (``kairos_wam_switches``): one-step video ("Simple-WAM"), co-denoising of latent actions
    and the input-side UAS mask. Training the released weights in a different mode silently
    hurts quality, so the config copies the record. Co-denoising additionally needs extracted latents
    (``CO_LATENT`` in the config); with ``CO_LATENT = None`` it is switched off (action-only post-training).
    Environment overrides (0/1):
    ``KAIROS_SIMPLE_WAM``, ``KAIROS_CO_DENOISE``, ``KAIROS_UAS_INPUT_MASK``.
    """
    from kairos.pipelines.diffsynth._impl.wam_checkpoint_meta import read_checkpoint_switches
    record = read_checkpoint_switches(checkpoint, handled_keys=('simple_wam_cfg', 'co_denoise_cfg', 'uas_input_mask_cfg')) if os.path.isfile(checkpoint) else None
    if record is None and not os.path.isfile(checkpoint):
        raise FileNotFoundError(f'initial checkpoint not found: {checkpoint}')
    record = record or {}
    args = pipeline['pipeline_args']

    def flag(env, default):
        v = os.environ.get(env)
        return (v == '1') if v in ('0', '1') else bool(default)

    sw = dict(record.get('simple_wam_cfg') or {})
    if flag('KAIROS_SIMPLE_WAM', sw.get('enabled')):
        args['simple_wam_cfg'] = dict(enabled=True, pure_noise_prob=float(sw.get('pure_noise_prob', 0.5)),
                                      pure_noise_video_loss_weight=float(sw.get('pure_noise_video_loss_weight', 1.0)))
    else:
        args.pop('simple_wam_cfg', None)

    co = dict(record.get('co_denoise_cfg') or {})
    user = dict(data_train.get('co_latent') or {})       # CO_LATENT of the config: subdir / latent_dirs / stats_path
    has_latents = bool(user.get('subdir') or user.get('latent_dirs'))
    if co.get('enabled') and flag('KAIROS_CO_DENOISE', has_latents):
        if not has_latents:
            raise ValueError('co-denoising needs extracted CD-LAM latents: set CO_LATENT in the config '
                             '(docs/LATENTS.md), or leave CO_LATENT = None for action-only post-training')
        # The samples co-denoise the extracted CD-LAM latent actions with the UAS actions, as in pre-training.
        co['paired_stage'] = dict(type='LoadPairedLatentAction',
                                  expected_dim=int((co.get('paired_stage') or {}).get('expected_dim', 32)))
        args['co_denoise_cfg'] = co
        data_train['co_latent'] = dict(user, dim=co['paired_stage']['expected_dim'])
    else:
        # Action-only post-training (CO_LATENT = None): co-denoising is switched off, so training uses only the
        # UAS actions, and inference, which follows the post-trained checkpoint's record, predicts only them.
        args.pop('co_denoise_cfg', None)
        data_train.pop('co_latent', None)

    um = dict(record.get('uas_input_mask_cfg') or {})
    if flag('KAIROS_UAS_INPUT_MASK', um.get('enabled')):
        args['uas_input_mask_cfg'] = dict(enabled=True)
    else:
        args.pop('uas_input_mask_cfg', None)

    out = dict(simple_wam=args.get('simple_wam_cfg', {'enabled': False}),
               co_denoise={'enabled': 'co_denoise_cfg' in args},
               uas_input_mask=args.get('uas_input_mask_cfg', {'enabled': False}))
    if verbose:
        print(f'[kairos] model switches from {os.path.basename(checkpoint)}: {out}', flush=True)
    return out
