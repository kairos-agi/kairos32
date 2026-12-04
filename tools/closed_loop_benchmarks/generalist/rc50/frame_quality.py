"""Reject corrupted RoboCasa camera frames (pure-noise renders) before they reach the policy or the VLM.

band_score/BAND_LIMIT copied verbatim from
rc50-exp1-full-effects1200-20261126-v1/frozen/frame_quality.py (RT audit_rgb_bands.py heuristic).
Measured here: noise frame 1.0, clean frame 0.045; a04 shadow: 534/7983 VLM inputs flagged, all in
the tasks that regressed (Coffee*, Turn*Stove, doors/drawers), ~0 in PnP.
"""

import numpy as np

CAMERAS = ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")
BAND_LIMIT = 0.36


def band_score(image):
    a = image[::2, 1:-1:4].astype(np.int16)
    b = image[::2, 2::4].astype(np.int16)[:, :a.shape[1]]
    delta = a - b
    roughness = np.max(abs(delta), axis=2)
    noisy = (roughness >= 22) & ((np.ptp(delta, axis=2) >= 12) | (roughness >= 45))
    quarter_width = noisy.shape[1] // 4
    quarters = noisy[:, :quarter_width * 4].reshape(-1, 4, quarter_width)
    weakest_quarter = quarters.mean(axis=2).min(axis=1)
    return float(np.convolve(weakest_quarter, np.ones(8) / 8, mode="valid").max())


def bad_cameras(raw):
    """{camera: score} for every camera whose frame is a noise render (empty dict = clean)."""
    bad = {}
    for camera in CAMERAS:
        rgb = np.asarray(raw.get(camera + "_image"))
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            bad[camera] = -1.0
            continue
        score = band_score(rgb[::-1])
        if score >= BAND_LIMIT:
            bad[camera] = round(score, 3)
    return bad


def clean_observation(env, raw, step, events, retries=2):
    """Return raw, or a re-rendered observation of the same physics state if a frame is noise."""
    bad = bad_cameras(raw)
    if not bad:
        return raw
    event = {"step": step, "bad": bad, "attempts": 0}
    for _ in range(retries):
        event["attempts"] += 1
        try:
            fresh = env._get_observations(force_update=True)
        except (RuntimeError, ValueError, AttributeError) as exc:
            event["refresh_error"] = type(exc).__name__
            break
        merged = dict(raw)
        merged.update(fresh)
        still = bad_cameras(merged)
        if not still:
            event["recovered"] = True
            events.append(event)
            return merged
        raw, event["still_bad"] = merged, still
    event["recovered"] = False
    events.append(event)
    return raw
