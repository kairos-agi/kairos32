# SPDX-License-Identifier: Apache-2.0
"""Post-training windows from a local LeRobot v2.0 / v2.1 dataset, encoded into UAS-256.

Each sample is one window of the dataset, in the format the Kairos model was pre-trained with:

* ``video``: ``horizon / video_action_ratio + 1`` frames (PIL images), the observation at t0
  followed by future frames; all configured cameras are concatenated left to right and
  resized to ``width x height``;
* ``robot_state`` / ``robot_action``: UAS-256 vectors normalized with the q01/q99 stats of
  this embodiment (``tools/compute_uas_stats.py``). The state is observed at t0, the action
  targets are rows t0+1 .. t0+horizon (next-step protocol);
* ``*_mask``: which of the 256 dimensions this embodiment actually provides. Missing
  dimensions are never supervised;
* ``prompt``: the episode task text inside ``PROMPT_TEMPLATE``;
* fps fields used by the FPS-aware RoPE, and (when co-denoising is on) empty latent-action
  tokens: post-training data has no paired latent actions, so those samples are trained as
  plain UAS exactly like unpaired samples in pre-training.

The mapping from your parquet columns to UAS slots is the ``embodiment`` dict, see
``docs/DATA.md`` and ``configs/posttrain/example_embodiment.py``.
"""
from __future__ import annotations

import bisect
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .builder import DATASETS
from .uas_wholebody.schema import CanonicalFrame, UAS_VERSION, encode_sequence, pack_dex_hands
from .uas_wholebody.stats import normalize_q1_q99
from kairos.latent.pairs import latent_tokens
from kairos.commons.fps_rope.fastwam_fps import derive_fastwam_fps_rates

PROMPT_TEMPLATE = "A video recorded from a robot's point of view executing the following instruction: {task}"

# field name -> (UAS slot, offset inside the slot, max length)
_SIDE_FIELDS = {
    'arm_joint.left': ('arm_joint', 0, 7), 'arm_joint.right': ('arm_joint', 7, 7),
    'gripper.left': ('gripper', 0, 1), 'gripper.right': ('gripper', 1, 1),
    'dex_hand_joint.left': ('dex_hand_joint', 0, 24), 'dex_hand_joint.right': ('dex_hand_joint', 24, 24),
    'eef_pose.left': ('eef_pose', 0, 7), 'eef_pose.right': ('eef_pose', 1, 7),
    'leg_joint.left': ('leg_joint', 0, 6), 'leg_joint.right': ('leg_joint', 6, 6),
    'waist': ('waist', 0, 3),   # yaw, pitch, roll (prefix)
    'head': ('head', 0, 2),     # yaw, pitch (prefix)
    'torso': ('torso', 0, 6),   # up to 6 dataset-defined channels; needs embodiment['torso_contract']
}
_SLOT_DIM = {'arm_joint': 14, 'gripper': 2, 'dex_hand_joint': 48, 'eef_pose': 18,
             'leg_joint': 12, 'waist': 5, 'head': 2, 'torso': 6}


def _check_embodiment(emb: dict) -> dict:
    emb = dict(emb)
    for key in ('cameras', 'state', 'action'):
        if key not in emb:
            raise ValueError(f'embodiment needs "{key}"')
    if not emb['cameras']:
        raise ValueError('embodiment needs at least one camera')
    emb.setdefault('arm_control_mode', 'joint')
    if emb['arm_control_mode'] not in ('joint', 'eef'):
        raise ValueError('arm_control_mode must be "joint" or "eef"')
    for kind in ('state', 'action'):
        for name, (column, idx) in emb[kind].items():
            if name not in _SIDE_FIELDS:
                raise ValueError(f'{kind}: unsupported field {name!r}; supported: {sorted(_SIDE_FIELDS)}')
            n = len(list(idx))
            limit = _SIDE_FIELDS[name][2]
            if name.startswith('eef_pose') and n != 7:
                raise ValueError(f'{name}: needs 7 indices (x, y, z + quaternion)')
            if n == 0 or n > limit:
                raise ValueError(f'{name}: expected 1..{limit} indices, got {n}')
    if set(emb['state']) != set(emb['action']):
        # Relative (delta) slots need the same field in state and action; keep it simple.
        raise ValueError('state and action must declare the same fields')
    if emb['arm_control_mode'] == 'eef' and not any(k.startswith('eef_pose') for k in emb['action']):
        raise ValueError('arm_control_mode="eef" needs eef_pose fields')
    if emb['arm_control_mode'] == 'joint' and not any(k.startswith('arm_joint') for k in emb['action']):
        raise ValueError('arm_control_mode="joint" needs arm_joint fields')
    grip = dict(emb.get('gripper') or {})
    grip.setdefault('closed', 0.0)
    grip.setdefault('open', 1.0)
    if float(grip['closed']) == float(grip['open']):
        raise ValueError('gripper closed and open values must differ')
    emb['gripper'] = grip
    emb.setdefault('quaternion_order', 'xyzw')
    if emb['quaternion_order'] not in ('xyzw', 'wxyz'):
        raise ValueError('quaternion_order must be xyzw or wxyz')
    if 'torso' in emb['action']:
        contract = emb.get('torso_contract')
        if not isinstance(contract, dict) or not all(contract.get(k) for k in ('state', 'action', 'units', 'frame')):
            raise ValueError('torso needs embodiment["torso_contract"] = dict(state=..., action=..., units=..., frame=...) '
                             'describing what the channels are (they are stored as given, not converted)')
    return emb


def check_embodiments(embodiment):
    """One embodiment dict, or {state width: embodiment} for datasets that mix robot variants
    (e.g. 26-D and 44-D recordings of one humanoid). Every variant must share cameras and control mode."""
    if isinstance(embodiment, dict) and embodiment and all(isinstance(k, int) for k in embodiment):
        embs = {int(k): _check_embodiment(v) for k, v in embodiment.items()}
        first = next(iter(embs.values()))
        for e in embs.values():
            if e['cameras'] != first['cameras'] or e['arm_control_mode'] != first['arm_control_mode']:
                raise ValueError('embodiment variants must share cameras and arm_control_mode')
        return embs
    return {None: _check_embodiment(embodiment)}


def select_embodiment(embs: dict, row_by_column: dict) -> dict:
    """The variant for one recording: chosen by the width of the first state column it reads."""
    if None in embs:
        return embs[None]
    for width, emb in embs.items():
        column = next(iter(emb['state'].values()))[0]
        if len(np.asarray(row_by_column[column]).reshape(-1)) == width:
            return emb
    widths = {c: len(np.asarray(v).reshape(-1)) for c, v in row_by_column.items()}
    raise ValueError(f'no embodiment variant for column widths {widths}; variants: {sorted(embs)}')


def canonical_frame(row_by_column: dict, spec: dict, emb: dict) -> CanonicalFrame:
    """One parquet row (dict of column -> 1D array) -> CanonicalFrame with field masks."""
    values = {slot: np.zeros(dim, np.float32) for slot, dim in _SLOT_DIM.items()}
    masks = {slot: np.zeros(dim, bool) for slot, dim in _SLOT_DIM.items()}
    eef = np.zeros((2, 7), np.float32)
    eef[:, 6] = 1.0  # identity quaternion (xyzw) for an unused side
    eef_mask = np.zeros(18, bool)
    dex = {'left': None, 'right': None}
    for name, (column, idx) in spec.items():
        v = np.asarray(row_by_column[column], np.float32)[list(idx)]
        if not np.isfinite(v).all():
            raise ValueError(f'{name}: non-finite value')
        slot, off, _ = _SIDE_FIELDS[name]
        if slot == 'eef_pose':
            q = v[3:7] if emb['quaternion_order'] == 'xyzw' else v[[4, 5, 6, 3]]
            eef[off] = np.r_[v[:3], q]
            eef_mask[off * 9: off * 9 + 9] = True
        elif slot == 'dex_hand_joint':
            dex[name.split('.')[1]] = v
        elif slot == 'gripper':
            g = emb['gripper']
            openness = (float(v[0]) - float(g['closed'])) / (float(g['open']) - float(g['closed']))
            values[slot][off] = np.clip(openness, 0.0, 1.0)
            masks[slot][off] = True
        else:
            values[slot][off: off + v.size] = v
            masks[slot][off: off + v.size] = True
    kwargs, field_masks = {}, {}
    if any(x is not None for x in dex.values()):
        d, dm = pack_dex_hands(left=dex['left'], right=dex['right'])
        kwargs['dex_hand_joint'], field_masks['dex_hand_joint'] = d, dm.tolist()
    if eef_mask.any():
        kwargs['eef_pose'], field_masks['eef_pose'] = eef, eef_mask.tolist()
    for slot in ('arm_joint', 'gripper', 'leg_joint', 'waist', 'head', 'torso'):
        if masks[slot].any():
            kwargs[slot], field_masks[slot] = values[slot], masks[slot].tolist()
    metadata = {'field_masks': field_masks}
    if 'torso' in kwargs:
        metadata['torso_contract'] = dict(emb['torso_contract'])
    return CanonicalFrame(metadata=metadata, **kwargs)


def encode_window(states: list, actions: list, emb: dict):
    """Raw UAS-256 (not normalized) state/action sequences and masks for one window."""
    s = [canonical_frame(r, emb['state'], emb) for r in states]
    a = [canonical_frame(r, emb['action'], emb) for r in actions]
    return encode_sequence(s, a, emb['arm_control_mode'])


class LeRobotEpisodeReader:
    """Minimal reader for the LeRobot v2.0 / v2.1 on-disk layout (one parquet + one mp4 per episode)."""

    def __init__(self, root: str):
        self.root = Path(root)
        self.info = json.loads((self.root / 'meta/info.json').read_text())
        version = str(self.info.get('codebase_version', ''))
        if not version.startswith('v2'):
            raise ValueError(f'{root}: LeRobot {version!r} is not supported (v2.0 / v2.1 only)')
        self.fps = float(self.info['fps'])
        self.chunks_size = int(self.info.get('chunks_size', 1000))
        self.episodes = [json.loads(l) for l in (self.root / 'meta/episodes.jsonl').read_text().splitlines() if l.strip()]
        tasks_file = self.root / 'meta/tasks.jsonl'
        self.tasks = {}
        if tasks_file.is_file():
            for l in tasks_file.read_text().splitlines():
                if l.strip():
                    t = json.loads(l)
                    self.tasks[int(t['task_index'])] = str(t['task'])

    def episode_task(self, ep: dict):
        """Task text of an episode: ``tasks`` holds strings in LeRobot v2.x, some exports store task indices."""
        tasks = ep.get('tasks') or []
        if not tasks:
            return None
        t = tasks[0]
        if isinstance(t, int) or (isinstance(t, str) and t.isdigit() and int(t) in self.tasks):
            return self.tasks.get(int(t))
        return str(t)

    def _fmt(self, template: str, ep: int, **kw) -> Path:
        return self.root / template.format(episode_chunk=ep // self.chunks_size, episode_index=ep, **kw)

    def parquet_path(self, ep: int) -> Path:
        return self._fmt(self.info['data_path'], ep)

    def video_path(self, ep: int, key: str) -> Path:
        return self._fmt(self.info['video_path'], ep, video_key=key)


@lru_cache(maxsize=8)
def _read_columns(path: str, columns: tuple) -> dict:
    import pyarrow.parquet as pq
    t = pq.read_table(path, columns=list(columns))
    out = {}
    for c in columns:
        col = t.column(c).to_pylist()
        out[c] = np.asarray(col, np.float32) if not isinstance(col[0], (int, str)) else np.asarray(col)
    return out


class _Video:
    """Frame access by index; decord when available, PyAV otherwise."""

    def __init__(self, path: str):
        self.path = path
        try:
            from decord import VideoReader, cpu
            self._vr = VideoReader(path, ctx=cpu(0), num_threads=1)
            self._frames = None
        except Exception:  # decord missing or codec unsupported (e.g. AV1)
            import av
            with av.open(path) as c:
                self._frames = [f.to_ndarray(format='rgb24') for f in c.decode(video=0)]
            self._vr = None

    def __len__(self):
        return len(self._vr) if self._vr is not None else len(self._frames)

    def get(self, ids):
        if self._vr is not None:
            return self._vr.get_batch(list(ids)).asnumpy()
        return np.stack([self._frames[i] for i in ids])


@lru_cache(maxsize=8)
def _open_video(path: str) -> _Video:
    return _Video(path)


@DATASETS.register_module()
class LeRobotPosttrainDataset(torch.utils.data.Dataset):
    def __init__(self, root, embodiment, stats_path, width=448, height=256, action_horizon=32,
                 video_action_ratio=4, episodes=None, prompt=None, co_latent=None,
                 task_balance=None, prompt_template=PROMPT_TEMPLATE, ref_cfg=None):
        """
        root: local LeRobot v2.x dataset directory (or a list of directories with the same layout).
        embodiment: column -> UAS slot mapping, see docs/DATA.md and docs/EXAMPLES.md; or
            {state width: mapping} when one dataset mixes recordings of different widths.
        stats_path: q01/q99 stats json written by tools/compute_uas_stats.py for this embodiment.
        action_horizon: action targets per sample (multiple of 4 * video_action_ratio).
        video_action_ratio: one video frame every this many action frames (4 at 30 fps = 7.5 Hz video).
        episodes: optional list of episode indices to use (e.g. to hold out a validation split).
        prompt: fixed instruction for every episode instead of the dataset task text.
        co_latent: None (no co-denoising) or, for a co-denoising checkpoint, dict(
                dim=32,                       # latent size of the checkpoint
                subdir='kairos_latents',      # per-root folder written by tools/extract_latents.py,
                                              # or latent_dirs=[...] (one folder per root) when the
                                              # dataset itself is read-only
                stats_path=...,               # tools/compute_latent_stats.py output; or one per root; a root's
                                              # entry may also be dict(default=path, episodes={index: path})
                                              # when some of its episodes need their own statistics
            ). Without ``subdir`` the latent tokens are emitted empty and masked (plain action training).
        ref_cfg: passed by the dataset builder; unused.
        task_balance: None (every window equally likely), 'root' (every dataset root equally likely,
            e.g. one root per task) or 'instruction' (every distinct instruction text equally likely).
            Sets ``sample_weights``, which DistributedWeightedSampler draws from.
        """
        self.embs = check_embodiments(embodiment)
        self.emb = next(iter(self.embs.values()))   # cameras / control mode are shared by all variants
        self.width, self.height = int(width), int(height)
        self.horizon, self.ratio = int(action_horizon), int(video_action_ratio)
        if self.horizon <= 0 or self.horizon % (4 * self.ratio):
            raise ValueError('action_horizon must be a positive multiple of 4 * video_action_ratio '
                             '(the video VAE compresses time by 4)')
        self.stats = json.loads(Path(stats_path).read_text())
        if self.stats.get('uas_version') != UAS_VERSION:
            raise ValueError(f'{stats_path}: stats were computed for a different UAS layout')
        if self.stats.get('arm_control_mode') != self.emb['arm_control_mode']:
            raise ValueError(f'{stats_path}: stats are for arm_control_mode={self.stats.get("arm_control_mode")!r}')
        self.prompt_template = prompt_template
        self.columns = tuple(sorted({c for e in self.embs.values() for spec in (e['state'], e['action'])
                                     for c, _ in spec.values()}))
        roots = [root] if isinstance(root, (str, Path)) else list(root)
        self.readers = [LeRobotEpisodeReader(r) for r in roots]
        fps = {r.fps for r in self.readers}
        if len(fps) != 1:
            raise ValueError(f'all roots must share one fps, got {sorted(fps)}')
        self.native_fps = fps.pop()
        wanted = None if episodes is None else {int(e) for e in episodes}
        self.items, self.ends, total = [], [], 0
        for ri, reader in enumerate(self.readers):
            for ep in reader.episodes:
                idx = int(ep['episode_index'])
                if wanted is not None and idx not in wanted:
                    continue
                n = int(ep['length'])
                windows = n - self.horizon   # rows t0 .. t0 + horizon must exist
                if windows <= 0:
                    continue
                text = prompt or reader.episode_task(ep)
                if not text:
                    raise ValueError(f'episode {idx} has no task text; pass prompt=...')
                total += windows
                self.items.append(dict(reader=ri, episode=idx, frames=n, prompt=prompt_template.format(task=str(text).strip())))
                self.ends.append(total)
        if not self.items:
            raise ValueError('no episode is longer than the action horizon')
        self.fps = derive_fastwam_fps_rates(meta_fps=self.native_fps,
                                            action_video_freq_ratio=self.ratio).as_sample_dict()
        co = dict(co_latent or {})
        self.co_dim = int(co['dim']) if co else None
        self.co_dirs, self.co_stats, self.co_strides = None, None, None
        if co.get('subdir') or co.get('latent_dirs'):
            stats = co.get('stats_path')
            stats = [stats] * len(roots) if isinstance(stats, (str, Path, dict)) else list(stats or [])
            if len(stats) != len(roots):
                raise ValueError('co_latent.stats_path: one path, or one per dataset root')
            dirs = co.get('latent_dirs')
            dirs = ([dirs] if isinstance(dirs, (str, Path)) else list(dirs)) if dirs else [Path(r) / co['subdir'] for r in roots]
            if len(dirs) != len(roots):
                raise ValueError('co_latent.latent_dirs: one folder per dataset root')
            self.co_dirs = [Path(d) for d in dirs]
            self.co_stats = [x if isinstance(x, dict) else dict(default=str(x)) for x in stats]
            self.co_strides = []
            for d, st in zip(self.co_dirs, self.co_stats):
                man = d / 'manifest.json'
                paths = [st.get('default')] + list((st.get('episodes') or {}).values())
                missing = [p for p in paths if p and not Path(p).is_file()]
                if not man.is_file() or missing or not st.get('default'):
                    raise FileNotFoundError(f'latents not prepared: need {man} and the stats {missing or paths} '
                                            '(tools/extract_latents.py, tools/compute_latent_stats.py)')
                self.co_strides.append(int(json.loads(man.read_text()).get('stride', 1)))
        windows = np.diff(np.r_[0, self.ends]).astype(np.float64)
        if task_balance not in (None, False, 'root', 'instruction'):
            raise ValueError("task_balance must be None, 'root' or 'instruction'")
        if task_balance:
            key = (lambda it: it['reader']) if task_balance == 'root' else (lambda it: it['prompt'])
            per_task = {}
            for item, w in zip(self.items, windows):
                per_task[key(item)] = per_task.get(key(item), 0.0) + w
            weights = [np.full(int(w), 1.0 / per_task[key(item)]) for item, w in zip(self.items, windows)]
        else:
            weights = [np.ones(int(w)) for w in windows]
        self.sample_weights = np.concatenate(weights)

    def __len__(self):
        return self.ends[-1]

    def locate(self, index):
        if index < 0 or index >= len(self):
            raise IndexError(index)
        i = bisect.bisect_right(self.ends, int(index))
        return self.items[i], int(index) - (self.ends[i - 1] if i else 0)

    def rows(self, item):
        reader = self.readers[item['reader']]
        cols = _read_columns(str(reader.parquet_path(item['episode'])), self.columns)
        n = len(next(iter(cols.values())))
        if n != item['frames']:
            raise ValueError(f"episode {item['episode']}: parquet has {n} rows, episodes.jsonl says {item['frames']}")
        return cols

    def images(self, item, ids):
        reader = self.readers[item['reader']]
        arrays = []
        for key in self.emb['cameras']:
            video = _open_video(str(reader.video_path(item['episode'], key)))
            if max(ids) >= len(video):
                raise ValueError(f'{key}: video shorter than the parquet (episode {item["episode"]})')
            arrays.append(video.get(ids))
        h = min(a.shape[1] for a in arrays)
        arrays = [a if a.shape[1] == h else np.stack([np.asarray(Image.fromarray(x).resize(
            (round(x.shape[1] * h / x.shape[0]), h), Image.Resampling.BILINEAR)) for x in a]) for a in arrays]
        frames = np.concatenate(arrays, axis=2)
        return [Image.fromarray(x).resize((self.width, self.height), Image.Resampling.BILINEAR) for x in frames]

    def encode(self, cols, start):
        sid = np.arange(start, start + self.horizon)
        state_rows = [{c: cols[c][i] for c in self.columns} for i in sid]
        action_rows = [{c: cols[c][i + 1] for c in self.columns} for i in sid]
        batch = encode_window(state_rows, action_rows, select_embodiment(self.embs, state_rows[0]))
        sv = normalize_q1_q99(batch.states, self.stats['state'], batch.states_mask)
        av = normalize_q1_q99(batch.actions, self.stats['action'], batch.actions_mask)
        return sv, av, batch.states_mask, batch.actions_mask

    def __getitem__(self, index):
        item, start = self.locate(index)
        cols = self.rows(item)
        sv, av, sm, am = self.encode(cols, start)
        n_video = self.horizon // self.ratio + 1
        sample = dict(
            video=self.images(item, list(range(start, start + self.horizon + 1, self.ratio))),
            video_mask=torch.ones(n_video, dtype=torch.bool),
            prompt=item['prompt'],
            robot_state=torch.from_numpy(sv[0]), robot_state_mask=torch.from_numpy(sm[0]),
            robot_state_all=torch.from_numpy(sv), robot_state_all_mask=torch.from_numpy(sm),
            robot_action=torch.from_numpy(av), robot_action_mask=torch.from_numpy(am),
            **self.fps)
        if self.co_dim:
            if self.co_dirs is not None:
                ri = item['reader']
                st = self.co_stats[ri]
                stats = (st.get('episodes') or {}).get(item['episode'], (st.get('episodes') or {}).get(str(item['episode']), st['default']))
                sample.update(latent_tokens(str(self.co_dirs[ri] / f"episode_{item['episode']:06d}.npy"),
                                            str(stats), start, self.horizon, self.co_strides[ri], self.co_dim))
            else:
                sample.update(co_latent_action=torch.zeros(self.horizon, self.co_dim),
                              co_latent_mask=torch.zeros(self.horizon, self.co_dim, dtype=torch.bool),
                              co_latent_valid=torch.tensor(False))
            # latent tokens run on the native frame clock, one per predicted action frame
            sample['co_latent_fps'] = torch.tensor(float(self.native_fps))
        return sample
