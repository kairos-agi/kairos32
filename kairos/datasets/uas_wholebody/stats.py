"""q1/q99 on canonical encoded targets, with explicit layout binding."""
import numpy as np
from .schema import UAS_DIM, UAS_VERSION, validate_uas

STATS_VERSION = UAS_VERSION + '_q1_q99'


def compute_q1_q99(values, masks):
    v, m = validate_uas(values, masks)
    v, m = v.reshape(-1, UAS_DIM), m.reshape(-1, UAS_DIM).copy()
    m[:, 32:34] = False  # openness retains its own scale
    lo, hi = np.zeros(UAS_DIM), np.zeros(UAS_DIM)
    counts = m.sum(0)
    for i in np.flatnonzero(counts):
        lo[i], hi[i] = np.quantile(v[m[:, i], i], [0.01, 0.99])
    return dict(q1=lo.tolist(), q99=hi.tolist(), valid=(counts > 0).tolist(), count=counts.tolist())


def _transform(values, block, mask, inverse=False, clip=True):
    out, m = validate_uas(values, mask)
    out = out.copy()
    lo, hi = (np.asarray(block[k], np.float32) for k in ('q1', 'q99'))
    valid = np.asarray(block['valid'], bool).copy()
    if lo.shape != (256,) or hi.shape != (256,) or valid.shape != (256,):
        raise ValueError('stats must contain 256-D q1/q99/valid')
    if not np.isfinite(lo).all() or not np.isfinite(hi).all() or (lo[valid] > hi[valid]).any():
        raise ValueError('invalid quantile bounds')
    valid[32:34] = False; valid[238:] = False
    missing = m.any(axis=tuple(range(m.ndim-1))) & ~valid
    missing[32:34] = False
    if missing.any():
        raise ValueError(f'active dimensions missing stats: {np.flatnonzero(missing).tolist()}')
    scale = np.maximum(hi - lo, 1e-6)
    if inverse:
        out[..., valid] = (out[..., valid] + 1) * 0.5 * scale[valid] + lo[valid]
    else:
        out[..., valid] = 2 * (out[..., valid] - lo[valid]) / scale[valid] - 1
        if clip:
            out[..., valid] = np.clip(out[..., valid], -1, 1)
    out[~m] = 0
    return out


def normalize_q1_q99(values, block, mask, *, clip=True):
    return _transform(values, block, mask, clip=clip)


def denormalize_q1_q99(values, block, mask):
    return _transform(values, block, mask, inverse=True)
