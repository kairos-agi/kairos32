# SPDX-License-Identifier: Apache-2.0
"""Optional-mode switches stored inside every checkpoint written while one of them is on.

The training module registers its normalized ``simple_wam_cfg`` / ``co_denoise_cfg`` /
``uas_input_mask_cfg`` once; checkpoint writers then save safetensors with an extra
``kairos_wam_switches`` metadata entry. The record travels with the file (hard links,
copies), so evaluation reads the exact switches each checkpoint was
trained with. With every switch off nothing is registered and the writers call
``accelerator.save`` exactly as before.

A reader that does not implement a switch the record *enables* cannot reproduce the
training mode, which is a silent train/infer mismatch (metrics degrade, nothing
fails). ``read_checkpoint_switches`` therefore raises on enabled switch keys outside
``KNOWN_SWITCH_KEYS`` (or outside the caller's own ``handled_keys``).
"""
from __future__ import annotations

import json
import os
from collections import OrderedDict

META_KEY = 'kairos_wam_switches'

# Every switch key this code version knows about. Extend this tuple, the normalize_*
# helper, and every reader that applies switches, in the same change.
KNOWN_SWITCH_KEYS = ('simple_wam_cfg', 'co_denoise_cfg', 'uas_input_mask_cfg', 'benchmark_input_encoders')

# What a caller that passes no `handled_keys` is assumed to implement. It deliberately
# stops at the two original switches: a reader written before a switch existed cannot
# apply it, so keeping this default narrow makes such a reader fail loudly instead of
# quietly running the wrong inference mode. A reader that DOES apply a newer switch opts
# in by passing handled_keys (normally KNOWN_SWITCH_KEYS).
DEFAULT_HANDLED_KEYS = ('simple_wam_cfg', 'co_denoise_cfg')

_SWITCHES: str | None = None


def switch_active(value) -> bool:
    """True when a recorded switch config means 'on'.

    Covers the shapes used so far ({'enabled': bool}, {'visibility'/'mode': ...}). An
    unrecognized non-empty shape counts as active so that an unknown switch fails loudly
    instead of being mistaken for 'off'.
    """
    if value is None or value is False:
        return False
    if isinstance(value, dict):
        if 'enabled' in value:
            return bool(value['enabled'])
        if not value:
            return False
        mode = value.get('mode', value.get('visibility'))
        if mode is not None:
            return str(mode).strip().lower() not in ('', 'off', 'none')
        return True
    return bool(value)


def validate_switch_record(record, handled_keys=None, source: str = '') -> None:
    """Raise if ``record`` enables a switch the caller does not apply.

    ``handled_keys`` is what the CALLER implements; it defaults to DEFAULT_HANDLED_KEYS
    (the two original switches), NOT to every key this module knows -- see that constant.
    Keys starting with '_' are reader annotations (e.g. ``_source``), not switches.
    """
    if not record:
        return
    known = frozenset(DEFAULT_HANDLED_KEYS if handled_keys is None else handled_keys)
    unknown = sorted(k for k in record
                     if not str(k).startswith('_') and k not in known and switch_active(record[k]))
    if not unknown:
        return
    if os.environ.get('KAIROS_WAM_SWITCHES_ALLOW_UNKNOWN', '0') == '1':
        print(f'[wam_switches] WARNING: {source or "switch record"} enables {unknown}, which this '
              'code does not apply; continuing because KAIROS_WAM_SWITCHES_ALLOW_UNKNOWN=1. '
              'Training and inference are NOT consistent.', flush=True)
        return
    raise RuntimeError(
        f'{source or "switch record"}: enables {unknown}, which this code does not apply. '
        'The checkpoint was trained in a mode this copy cannot reproduce, so inference would '
        'silently mismatch training. Update this code copy (wam_checkpoint_meta.KNOWN_SWITCH_KEYS '
        'plus the reader that applies switches), or set KAIROS_WAM_SWITCHES_ALLOW_UNKNOWN=1 to '
        'accept the mismatch deliberately.')


def set_checkpoint_switches(simple_wam_cfg, co_denoise_cfg, uas_input_mask_cfg=None) -> None:
    global _SWITCHES
    record = dict(simple_wam_cfg=simple_wam_cfg, co_denoise_cfg=co_denoise_cfg)
    # Recorded only when on, so runs that do not use it keep writing the exact same
    # record as before this switch existed (old readers stay happy).
    if switch_active(uas_input_mask_cfg):
        record['uas_input_mask_cfg'] = uas_input_mask_cfg
    on = any(switch_active(v) for v in record.values())
    _SWITCHES = json.dumps(record, sort_keys=True) if on else None


def checkpoint_switches() -> str | None:
    return _SWITCHES


def save_safetensors(accelerator, state_dict, path) -> None:
    """``accelerator.save(state_dict, path, safe_serialization=True)`` plus the switch record."""
    if _SWITCHES is None:
        accelerator.save(state_dict, path, safe_serialization=True)
        return
    if not accelerator.is_main_process:
        return
    from accelerate.utils.other import clean_state_dict_for_safetensors
    from safetensors.torch import save_file
    if isinstance(state_dict, OrderedDict):
        state_dict = clean_state_dict_for_safetensors(state_dict)
    save_file(state_dict, path, metadata={'format': 'pt', META_KEY: _SWITCHES})


def read_checkpoint_switches(path, handled_keys=None) -> dict | None:
    """The switch record of a safetensors checkpoint (header only), or None.

    Raises if the record enables a switch outside ``handled_keys`` (default:
    ``DEFAULT_HANDLED_KEYS``) -- see ``validate_switch_record``.
    """
    from safetensors import safe_open
    with safe_open(str(path), framework='pt') as handle:
        metadata = handle.metadata() or {}
        raw = metadata.get(META_KEY)
        legacy = metadata.get("qworld_wam_switches")
        if raw and legacy and json.loads(raw) != json.loads(legacy):
            raise ValueError("Conflicting switch metadata")
        raw = raw or legacy
    record = json.loads(raw) if raw else None
    validate_switch_record(record, handled_keys=handled_keys, source=str(path))
    return record
