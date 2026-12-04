"""UAS-aligned training slot masks; denormalized EEF actions are chunk-relative."""
from dataclasses import dataclass


@dataclass(frozen=True)
class SlotContract:
    mode: str
    state: tuple
    action: tuple

    def mask(self, kind):
        if kind not in ("state", "action"):
            raise ValueError("kind must be state or action")
        indices = getattr(self, kind)
        return [i in indices for i in range(256)]


def slots(*ranges):
    return tuple(i for start, stop in ranges for i in range(start, stop))


LIBERO_ACTIVE = slots((14, 23), (32, 33))
LIBERO = SlotContract("eef_left_chunk_relative_osc_scaled", LIBERO_ACTIVE, LIBERO_ACTIVE)
ROBOCASA50 = slots((14, 23), (32, 33))
ROBOTWIN = slots((0, 6), (7, 13), (32, 34))
CONTRACTS = {
    "libero": LIBERO,
    "libero_plus": LIBERO,
    "robocasa50": SlotContract("eef_left", ROBOCASA50, ROBOCASA50),
    "robotwin": SlotContract("joint_dual_arm", ROBOTWIN, ROBOTWIN),
}
