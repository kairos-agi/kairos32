from collections import defaultdict
import sys
import os
import json
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from safetensors import safe_open
from einops import rearrange



# *************************************************************************************
# mot code

# ***************************
# torch raw mot-mask || start
def gen_action_mask(
    action_seq_len,
    action_atten_mode='FA',
    device='cpu' # device argument so this runs on CPU or GPU
):

    if action_atten_mode == 'FA':
        action_mask = torch.ones((action_seq_len, action_seq_len), dtype=torch.bool, device=device)
    else:
        raise ValueError()
    return action_mask


def gen_video_mask(
    video_seq_len,
    video_tokens_per_frame,
    video_atten_mode='FA',
    window_size=3,
    dilated_length=4,
    device='cpu' # device argument so this runs on CPU or GPU
):

    assert video_seq_len % video_tokens_per_frame == 0
    num_frames = video_seq_len // video_tokens_per_frame
    
    assert video_atten_mode in ['SWA', 'DSWA', 'FA']

    if video_atten_mode == 'FA':
        video_mask = torch.ones((video_seq_len, video_seq_len), dtype=torch.bool, device=device)
    elif video_atten_mode == 'SWA':
        video_mask = torch.zeros((video_seq_len, video_seq_len), dtype=torch.bool, device=device) # all False
        for i in range(num_frames):
            for j in range(num_frames):
                # frame j inside the sliding window of frame i
                if abs(i - j) < window_size:
                    # token index ranges of frames i and j
                    start_i = i * video_tokens_per_frame
                    end_i = (i + 1) * video_tokens_per_frame
                    start_j = j * video_tokens_per_frame
                    end_j = (j + 1) * video_tokens_per_frame
                    # set that block to True
                    video_mask[start_i:end_i, start_j:end_j] = True
    elif video_atten_mode == 'DSWA':
        video_mask = torch.zeros((video_seq_len, video_seq_len), dtype=torch.bool, device=device) # all False
        for i in range(num_frames):
            for offset in range(-(window_size - 1), window_size):
                j = i + offset * dilated_length
                if 0 <= j < num_frames:
                    start_i = i * video_tokens_per_frame
                    end_i = (i + 1) * video_tokens_per_frame
                    start_j = j * video_tokens_per_frame
                    end_j = (j + 1) * video_tokens_per_frame
                    video_mask[start_i:end_i, start_j:end_j] = True
    else:
        raise ValueError(f"Invalid video attention mode: {video_atten_mode}")

    return video_mask


@torch.no_grad()
def build_mot_attention_mask(
    video_seq_len,
    action_seq_len,
    video_tokens_per_frame,
    num_history_frames,
    device,
    video_atten_mode='FA',
    action_atten_mode='FA',
    window_size=3,
    dilated_length=4,
    all_atten_history = False,
    restrict_history_query_to_history: bool = True,
):
    total_seq_len = video_seq_len + action_seq_len
    mask = torch.zeros((total_seq_len, total_seq_len), dtype=torch.bool, device=device)

    history_frame_tokens = min(video_tokens_per_frame * num_history_frames, video_seq_len)

    # video mask
    # history_frame_causal [history frame only seed history frame, other frames seed all frames]
    video_mask = gen_video_mask(video_seq_len=video_seq_len, 
                                video_tokens_per_frame=video_tokens_per_frame,
                                video_atten_mode=video_atten_mode,
                                window_size=window_size,
                                dilated_length=dilated_length,
                                device=device,
                                )
    if restrict_history_query_to_history:
        video_mask[:history_frame_tokens, history_frame_tokens:] = False
    if all_atten_history:
        video_mask[:, :history_frame_tokens] = True

    mask[:video_seq_len, :video_seq_len] = video_mask

    # action -> action || default if FA
    if action_atten_mode == 'FA':
        mask[video_seq_len:, video_seq_len:] = True
    else:
        raise NotImplementedError()

    # action -> history-frame video only
    mask[video_seq_len:, :history_frame_tokens ] = True
    return mask


@torch.no_grad()
def build_mot_attention_mask_dict(
    video_seq_len,
    action_seq_len,
    video_tokens_per_frame,
    num_history_frames,
    device,
    all_atten_history = False,
    atten_modes = ['FA', 'SWA', 'DSWA'],
    window_size=3,
    dilated_length=4,
    restrict_history_query_to_history: bool = True,
):
    attention_mask_d = dict()
    for atten_mode in atten_modes:
        attention_mask = build_mot_attention_mask(
            video_seq_len=video_seq_len,
            action_seq_len=action_seq_len,
            video_tokens_per_frame=video_tokens_per_frame,
            num_history_frames=num_history_frames,
            device=device,
            video_atten_mode=atten_mode,
            all_atten_history = all_atten_history,
            window_size=window_size,
            dilated_length=dilated_length,
            restrict_history_query_to_history=restrict_history_query_to_history,
        )
        attention_mask_d[atten_mode] = attention_mask
    return attention_mask_d


# torch raw mot-mask || start
# ***************************
# torch flex mot-mask || start


from functools import lru_cache

import torch
from torch.nn.attention.flex_attention import create_block_mask


@torch.no_grad()
def _build_mot_mask_mod(
    video_seq_len: int,
    action_seq_len: int,
    video_tokens_per_frame: int,
    num_history_frames: int,
    video_atten_mode: str = "FA",
    window_size: int = 3,
    dilated_length: int = 4,
    all_atten_history: bool = False,
    restrict_history_query_to_history: bool = True,
    action_attend_all_video: bool = False,
    video_attend_action: bool = False,
    action_attend_video_mode: str = None,
    action_real_len: int = -1,
    co_visibility: str = "mutual",
    co_valid: tuple = None,
    co_device=None,
):
    """
    Return mask_mod(b, h, q_idx, kv_idx) -> bool for the full mixed rules.

    Global index convention:
    - [0, video_seq_len)                  : video token
    - [video_seq_len, total_seq_len)     : action token

    Rules:
    1. video -> video: FA / SWA / DSWA
    2. video -> action: with video_attend_action=True future video sees every action;
       with restrict_history_query_to_history=True history video still sees only history video
    3. action -> action: Full Attention
    4. action -> video: all video with action_attend_all_video=True, otherwise history video only
    5. optionally, history video queries see only history video
    6. with all_atten_history=True every video query also sees history video
    """
    assert video_atten_mode in ["FA", "SWA", "DSWA"]
    assert video_seq_len % video_tokens_per_frame == 0

    if action_attend_video_mode is None:
        action_attend_video_mode = "all" if action_attend_all_video else "history"
    if action_attend_video_mode not in ("history", "all", "none", "all_history_causal"):
        raise ValueError(f"Invalid action_attend_video_mode: {action_attend_video_mode}")
    if action_attend_video_mode == "all":
        restrict_history_query_to_history = False
    # Simple-WAM: action reads every video token while history video keeps reading only
    # history ("first_frame_causal"); restrict_history_query_to_history is honoured.
    action_reads_all_video = action_attend_video_mode in ("all", "all_history_causal")
    if action_attend_video_mode == "all_history_causal" and (not restrict_history_query_to_history
                                                            or video_attend_action):
        raise ValueError("action_attend_video_mode='all_history_causal' needs "
                         "restrict_history_query_to_history=True and video_attend_action=False")

    # co-denoise: action tokens [0, action_real_len) are UAS, the rest LAM latent.
    #   mutual           : UAS <-> latent fully visible
    #   uas_reads_latent : UAS -> latent visible, latent -> UAS hidden
    # co_valid[b] False (no paired latent): UAS of sample b cannot read latent tokens,
    # so it behaves exactly like a UAS-only sample; its latent tokens carry no loss.
    co_enabled = action_real_len is not None and action_real_len >= 0
    if co_enabled:
        if co_visibility not in ("mutual", "uas_reads_latent"):
            raise ValueError(f"Invalid co_visibility: {co_visibility}")
        if not 0 < action_real_len < action_seq_len:
            raise ValueError(f"co-denoise needs 0 < action_real_len < action_seq_len, got {action_real_len}/{action_seq_len}")
    co_valid_t = None
    co_split_t = None
    if co_enabled and co_valid is not None:
        # [mask-co-split-v2] per-sample [B] tensors (indexed by b, like co_valid_t in the original): the UAS/latent
        # split and the pairing pattern stop being dynamo guards, so they no longer recompile flex fwd+bwd.
        co_valid_t = torch.tensor([bool(v) for v in co_valid], dtype=torch.bool, device=co_device)
        co_split_t = torch.full((len(co_valid),), video_seq_len + action_real_len, dtype=torch.int32, device=co_device)
    action_split_global = video_seq_len + (action_real_len if co_enabled else 0)
    # mask_mod must not close over the int split when the per-sample tensor exists: dynamo guards closure cells.
    co_split_int = None if co_split_t is not None else action_split_global

    total_seq_len = video_seq_len + action_seq_len
    num_frames = video_seq_len // video_tokens_per_frame
    history_frame_tokens = min(
        video_tokens_per_frame * num_history_frames, video_seq_len
    )

    def mask_mod(b, h, q_idx, kv_idx):
        q_is_video = q_idx < video_seq_len
        kv_is_video = kv_idx < video_seq_len

        q_is_action = ~q_is_video
        kv_is_action = ~kv_is_video

        has_history = history_frame_tokens > 0
        q_is_history_video = (q_idx < history_frame_tokens) if has_history else torch.zeros_like(q_idx, dtype=torch.bool)
        kv_is_history_video = (kv_idx < history_frame_tokens) if has_history else torch.zeros_like(kv_idx, dtype=torch.bool)

        # -------------------------
        # case 1: video -> video
        # -------------------------
        vv = q_is_video & kv_is_video

        if video_atten_mode == "FA":
            vv_visible = torch.ones_like(vv, dtype=torch.bool)

        elif video_atten_mode == "SWA":
            q_frame = q_idx // video_tokens_per_frame
            kv_frame = kv_idx // video_tokens_per_frame
            vv_visible = torch.abs(q_frame - kv_frame) < window_size

        elif video_atten_mode == "DSWA":
            q_frame = q_idx // video_tokens_per_frame
            kv_frame = kv_idx // video_tokens_per_frame
            frame_diff = kv_frame - q_frame
            vv_visible = (
                (frame_diff % dilated_length == 0)
                & (torch.abs(frame_diff // dilated_length) < window_size)
            )
        else:
            raise ValueError(f"Invalid video attention mode: {video_atten_mode}")

        # history queries see only history keys
        if restrict_history_query_to_history:
            vv_visible = vv_visible & ~(q_is_history_video & ~kv_is_history_video)

        # when on, every video query also sees history keys
        if all_atten_history:
            vv_visible = vv_visible | (q_is_video & kv_is_history_video)

        # -------------------------
        # case 2: action -> action
        # -------------------------
        aa_visible = q_is_action & kv_is_action
        if co_enabled:
            if co_split_t is not None:
                q_is_latent = q_idx >= co_split_t[b]
                kv_is_latent = kv_idx >= co_split_t[b]
            else:
                q_is_latent = q_idx >= co_split_int
                kv_is_latent = kv_idx >= co_split_int
            uas_reads_latent = q_is_action & ~q_is_latent & kv_is_latent
            if co_valid_t is not None:
                uas_reads_latent = uas_reads_latent & co_valid_t[b]
            latent_reads_uas = q_is_latent & kv_is_action & ~kv_is_latent
            if co_visibility != "mutual":
                latent_reads_uas = torch.zeros_like(latent_reads_uas)
            same_segment = q_is_action & kv_is_action & (q_is_latent == kv_is_latent)
            aa_visible = same_segment | uas_reads_latent | latent_reads_uas

        # -------------------------
        # case 3: action -> video
        # action_attend_video_mode controls whether action tokens read video tokens.
        # -------------------------
        if action_reads_all_video:
            av_visible = q_is_action & kv_is_video
        elif action_attend_video_mode == "history":
            av_visible = q_is_action & kv_is_video & kv_is_history_video
        elif action_attend_video_mode == "none":
            av_visible = torch.zeros_like(q_is_action, dtype=torch.bool)
        else:
            raise ValueError(f"Invalid action_attend_video_mode: {action_attend_video_mode}")

        # -------------------------
        # case 4: video -> action
        # video_attend_action=True: future video sees every action token.
        # If history queries may only see history, action must be masked here as well;
        # otherwise the training-time history K/V would depend on action, while the action-only
        # inference cache is precomputed without action, and the two would differ.
        # video_attend_action=False (default): video does not see action
        # -------------------------
        if video_attend_action:
            va_visible = q_is_video & kv_is_action
            if restrict_history_query_to_history:
                va_visible = va_visible & ~q_is_history_video
        else:
            va_visible = torch.zeros_like(q_is_video, dtype=torch.bool)

        visible = (vv & vv_visible) | aa_visible | av_visible | va_visible
        return visible

    return mask_mod, total_seq_len, history_frame_tokens


@torch.no_grad()
def _build_region_mask_mod(
    video_seq_len: int,
    action_seq_len: int,
    video_tokens_per_frame: int,
    num_history_frames: int,
    video_atten_mode: str = "FA",
    window_size: int = 3,
    dilated_length: int = 4,
    all_atten_history: bool = False,
    restrict_history_query_to_history: bool = True,
    mask_type: str = "video_action_mixed",
    action_attend_all_video: bool = False,
    video_attend_action: bool = False,
    action_attend_video_mode: str = None,
    action_real_len: int = -1,
    co_visibility: str = "mutual",
    co_valid: tuple = None,
    co_device=None,
):
    """
    Derive the mask_mod of each local region from the full mixed rules.

    Supported:
    - video_action_mixed               : [video + action, video + action]
    - video_only         : [video, video]
    - action_only        : [action, action]
    - action_with_video_cache  : [action, video + action]
                           i.e. q=action, kv=video+action
    """
    full_mask_mod, total_seq_len, _ = _build_mot_mask_mod(
        video_seq_len=video_seq_len,
        action_seq_len=action_seq_len,
        video_tokens_per_frame=video_tokens_per_frame,
        num_history_frames=num_history_frames,
        video_atten_mode=video_atten_mode,
        window_size=window_size,
        dilated_length=dilated_length,
        all_atten_history=all_atten_history,
        restrict_history_query_to_history=restrict_history_query_to_history,
        action_attend_all_video=action_attend_all_video,
        action_attend_video_mode=action_attend_video_mode,
        video_attend_action=video_attend_action,
        action_real_len=action_real_len,
        co_visibility=co_visibility,
        co_valid=co_valid,
        co_device=co_device,
    )

    assert mask_type in [
        "video_action_mixed",
        "video_only",
        "action_only",
        "action_with_video_cache",
        "video_with_action_cache",
    ]

    if mask_type == "video_action_mixed":
        q_len = total_seq_len
        kv_len = total_seq_len

        def region_mask_mod(b, h, q_idx, kv_idx):
            return full_mask_mod(b, h, q_idx, kv_idx)

    elif mask_type == "video_only":
        q_len = video_seq_len
        kv_len = video_seq_len

        def region_mask_mod(b, h, q_idx, kv_idx):
            # local index == global video index
            return full_mask_mod(b, h, q_idx, kv_idx)

    elif mask_type == "action_only":
        q_len = action_seq_len
        kv_len = action_seq_len

        def region_mask_mod(b, h, q_idx, kv_idx):
            # map the local action index back to the global index
            q_global = q_idx + video_seq_len
            kv_global = kv_idx + video_seq_len
            return full_mask_mod(b, h, q_global, kv_global)

    elif mask_type == "action_with_video_cache":
        q_len = action_seq_len
        kv_len = total_seq_len

        def region_mask_mod(b, h, q_idx, kv_idx):
            # q is a local action index and needs the offset
            # kv is a global [video+action] index, no offset
            q_global = q_idx + video_seq_len
            kv_global = kv_idx
            return full_mask_mod(b, h, q_global, kv_global)

    elif mask_type == "video_with_action_cache":
        q_len = video_seq_len
        kv_len = total_seq_len

        def region_mask_mod(b, h, q_idx, kv_idx):
            # q is a local video index, kv a global [video+action] index.
            return full_mask_mod(b, h, q_idx, kv_idx)

    else:
        raise ValueError(f"Invalid mask_type: {mask_type}")

    return region_mask_mod, q_len, kv_len


@lru_cache(maxsize=128)
def _cached_block_mask_by_type(
    video_seq_len: int,
    action_seq_len: int,
    video_tokens_per_frame: int,
    num_history_frames: int,
    video_atten_mode: str,
    window_size: int,
    dilated_length: int,
    all_atten_history: bool,
    restrict_history_query_to_history: bool,
    mask_type: str,
    block_size: int,
    device_str: str,
    action_attend_all_video: bool = False,
    video_attend_action: bool = False,
    action_attend_video_mode: str = None,
    action_real_len: int = -1,
    co_visibility: str = "mutual",
    co_valid: tuple = None,
):
    mask_mod, q_len, kv_len = _build_region_mask_mod(
        video_seq_len=video_seq_len,
        action_seq_len=action_seq_len,
        video_tokens_per_frame=video_tokens_per_frame,
        num_history_frames=num_history_frames,
        video_atten_mode=video_atten_mode,
        window_size=window_size,
        dilated_length=dilated_length,
        all_atten_history=all_atten_history,
        restrict_history_query_to_history=restrict_history_query_to_history,
        mask_type=mask_type,
        action_attend_all_video=action_attend_all_video,
        video_attend_action=video_attend_action,
        action_attend_video_mode=action_attend_video_mode,
        action_real_len=action_real_len,
        co_visibility=co_visibility,
        co_valid=co_valid,
        co_device=device_str,
    )

    # Per-sample co-denoise validity makes the mask depend on the batch index.
    per_sample = action_real_len is not None and action_real_len >= 0 and co_valid is not None
    return create_block_mask(
        mask_mod,
        B=len(co_valid) if per_sample else None,
        H=None,
        Q_LEN=q_len,
        KV_LEN=kv_len,
        device=device_str,
        BLOCK_SIZE=block_size,
    )


@torch.no_grad()
def build_mot_flex_block_mask(
    video_seq_len: int,
    action_seq_len: int,
    video_tokens_per_frame: int,
    num_history_frames: int,
    device: str,
    video_atten_mode: str = "FA",
    window_size: int = 3,
    dilated_length: int = 4,
    all_atten_history: bool = False,
    restrict_history_query_to_history: bool = True,
    block_size: int = 128,
    mask_type: str = "video_action_mixed",
    action_attend_all_video: bool = False,
    video_attend_action: bool = False,
    action_attend_video_mode: str = None,
    action_real_len: int = -1,
    co_visibility: str = "mutual",
    co_valid: tuple = None,
):
    """
    Single entry point returning the flex block mask of each region for a config.

    Args:
    - mask_type:
        - "video_action_mixed"              -> [video+action, video+action]
        - "video_only"        -> [video, video]
        - "action_only"       -> [action, action]
        - "action_with_video_cache" -> [action, video+action]
        - "video_with_action_cache" -> [video, video+action]
    """
    return _cached_block_mask_by_type(
        video_seq_len=video_seq_len,
        action_seq_len=action_seq_len,
        video_tokens_per_frame=video_tokens_per_frame,
        num_history_frames=num_history_frames,
        video_atten_mode=video_atten_mode,
        window_size=window_size,
        dilated_length=dilated_length,
        all_atten_history=all_atten_history,
        restrict_history_query_to_history=restrict_history_query_to_history,
        mask_type=mask_type,
        block_size=block_size,
        device_str=device,
        action_attend_all_video=action_attend_all_video,
        video_attend_action=video_attend_action,
        action_attend_video_mode=action_attend_video_mode,
        action_real_len=-1 if action_real_len is None else int(action_real_len),
        co_visibility=co_visibility,
        co_valid=None if co_valid is None else tuple(bool(v) for v in co_valid),
    )


@torch.no_grad()
def build_mot_flex_attention_mask_dict(
    video_seq_len,
    action_seq_len,
    video_tokens_per_frame,
    num_history_frames,
    device,
    all_atten_history = False,
    atten_modes = ['FA','SWA', 'DSWA'],
    mask_types = ['video_action_mixed', 'video_only', 'action_only', 'action_with_video_cache'],
    window_size = 3,
    dilated_length = 4,
    flex_block_size = 128,
    restrict_history_query_to_history: bool = True,
    action_attend_all_video: bool = False,
    video_attend_action: bool = False,
    action_attend_video_mode: str = None,
    action_real_len: int = -1,
    co_visibility: str = "mutual",
    co_valid: tuple = None,
):

    attention_mask_d = dict()

    if action_seq_len == 0:
        mask_types = ['video_only']
    elif video_seq_len == 0:
        mask_types = ['action_only']

    for mask_type in mask_types:

        if mask_type == 'action_only':
            # action_only use action part, so video attn do not need to be considered
            _atten_modes = ['FA']
        else:
            _atten_modes = atten_modes

        for atten_mode in _atten_modes:
            key_name = f"{mask_type}@{atten_mode}"

            flex_attn_mask = build_mot_flex_block_mask(
                video_seq_len=video_seq_len,
                action_seq_len=action_seq_len,
                video_tokens_per_frame=video_tokens_per_frame,
                num_history_frames=num_history_frames,
                device=device,
                video_atten_mode=atten_mode,
                window_size=window_size,
                dilated_length=dilated_length,
                all_atten_history=all_atten_history,
                restrict_history_query_to_history=restrict_history_query_to_history,
                mask_type=mask_type,
                block_size=flex_block_size,
                action_attend_all_video=action_attend_all_video,
                video_attend_action=video_attend_action,
                action_attend_video_mode=action_attend_video_mode,
                action_real_len=action_real_len,
                co_visibility=co_visibility,
                co_valid=co_valid,
            )

            extra_attn_info = dict() # when using flex attention, extra_attn_info is empty, just placeholder
            attention_mask_d[key_name] = [flex_attn_mask, extra_attn_info]

    return attention_mask_d


# torch flex mot-mask || end
# ****************************
# flash attention mot-mask-info || start

def build_mot_flash_attention_mask_info(
    video_seq_len,
    action_seq_len,
    video_tokens_per_frame,
    num_history_frames,
    device,
    all_atten_history = False,
    atten_modes = ['FA','SWA', 'DSWA'],
    mask_types = ['video_action_mixed', 'video_only', 'action_only', 'action_with_video_cache'],
    window_size = 3,
    dilated_length = 4,
    flex_block_size = 128,
    action_attend_all_video: bool = False,
    video_attend_action: bool = False,
    action_attend_video_mode: str = None,
):

    attention_mask_d = dict()

    if action_seq_len == 0:
        mask_types = ['video_only']
    elif video_seq_len == 0:
        mask_types = ['action_only']
    
    for mask_type in mask_types:

        if mask_type == 'action_only':
            # action_only use action part, so video attn do not need to be considered
            _atten_modes = ['FA']
        else:
            _atten_modes = atten_modes

        for atten_mode in _atten_modes:
            key_name = f"{mask_type}@{atten_mode}"

            if atten_mode == 'FA':
                real_window_size = -1
                real_dilated_length = 1
            elif atten_mode == 'SWA':
                real_window_size =window_size
                real_dilated_length = 1
            elif atten_mode == 'DSWA':
                real_window_size = window_size
                real_dilated_length = dilated_length
            else:
                raise ValueError(f"Invalid atten_mode: {atten_mode}")

            extra_attn_info = dict(
                video_tokens_per_frame=video_tokens_per_frame,
                num_history_frames=num_history_frames,
                window_size=real_window_size,
                dilated_length=real_dilated_length,
            )

            if atten_mode == 'DSWA':
                extra_attn_info['dswa_seq_len'] = video_seq_len
            else:
                extra_attn_info['dswa_seq_len'] = 1

            attn_mask = None

            attention_mask_d[key_name] = [attn_mask, extra_attn_info]


    return attention_mask_d
# flash attention mot-mask-info || end
# ****************************



def build_mot_attention_mask_info_dict_wrapper(
    video_seq_len,
    action_seq_len,
    video_tokens_per_frame,
    num_history_frames,
    device,
    all_atten_history = False,
    atten_modes = ['FA','SWA', 'DSWA'],
    mask_types = ['video_action_mixed', 'video_only', 'action_only', 'action_with_video_cache'],
    window_size = 3,
    dilated_length = 4,
    flex_block_size = 128,
    attn_method='flash',
    restrict_history_query_to_history: bool = True,
    action_attend_all_video: bool = False,
    video_attend_action: bool = False,
    action_attend_video_mode: str = None,
    action_real_len: int = -1,
    co_visibility: str = "mutual",
    co_valid: tuple = None,
):

    co_enabled = action_real_len is not None and action_real_len >= 0
    if co_enabled and attn_method != 'flex':
        raise NotImplementedError("co-denoise attention masks require attn_method='flex'")
    if action_attend_video_mode == "all_history_causal" and attn_method != 'flex':
        raise NotImplementedError("action_attend_video_mode='all_history_causal' requires attn_method='flex'")
    if attn_method == 'flex':
        attn_mask_d = build_mot_flex_attention_mask_dict(
            video_seq_len=video_seq_len,
            action_seq_len=action_seq_len,
            video_tokens_per_frame=video_tokens_per_frame,
            all_atten_history=all_atten_history,
            device=device,
            num_history_frames=num_history_frames,
            atten_modes=atten_modes,
            mask_types=mask_types,
            window_size=window_size,
            dilated_length=dilated_length,
            flex_block_size=flex_block_size,
            restrict_history_query_to_history=restrict_history_query_to_history,
            action_attend_all_video=action_attend_all_video,
            video_attend_action=video_attend_action,
            action_attend_video_mode=action_attend_video_mode,
            action_real_len=action_real_len,
            co_visibility=co_visibility,
            co_valid=co_valid,
        )
    elif attn_method == 'flash':
        attn_mask_d = build_mot_flash_attention_mask_info(
            video_seq_len=video_seq_len,
            action_seq_len=action_seq_len,
            video_tokens_per_frame=video_tokens_per_frame,
            num_history_frames=num_history_frames,
            device=device,
            all_atten_history=all_atten_history,
            atten_modes=atten_modes,
            mask_types=mask_types,
            window_size=window_size,
            dilated_length=dilated_length,
            flex_block_size=flex_block_size,
            action_attend_all_video=action_attend_all_video,
            video_attend_action=video_attend_action,
            action_attend_video_mode=action_attend_video_mode,
            # video_attend_action not supported in flash branch
        )
        
        

    else:
        raise ValueError(f"Invalid attn_method: {attn_method}")

    return attn_mask_d



