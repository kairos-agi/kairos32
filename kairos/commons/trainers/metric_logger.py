import math
import os
from numbers import Number
from typing import Mapping, Optional


class TensorboardMetricLogger:
    """Small TensorBoard scalar logger with safe no-op fallback."""

    def __init__(
        self,
        output_dir: str,
        enabled: bool = True,
        subdir: str = "tensorboard",
        flush_secs: int = 30,
    ):
        self.writer = None
        self.log_dir = os.path.join(output_dir, subdir)

        if not enabled:
            return

        try:
            from torch.utils.tensorboard import SummaryWriter
        except Exception as exc:
            print(f"[TensorBoard] Disabled: failed to import SummaryWriter ({exc})")
            return

        try:
            os.makedirs(self.log_dir, exist_ok=True)
            self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=flush_secs)
        except Exception as exc:
            self.writer = None
            print(f"[TensorBoard] Disabled: failed to initialize writer ({exc})")
            return

        print(f"[TensorBoard] Logging metrics to {self.log_dir}")

    @staticmethod
    def _to_scalar(value) -> Optional[float]:
        if value is None:
            return None
        if isinstance(value, Number):
            scalar = float(value)
        elif hasattr(value, "item"):
            try:
                scalar = float(value.item())
            except Exception:
                return None
        else:
            return None
        return scalar if math.isfinite(scalar) else None

    def log_scalars(self, metrics: Mapping[str, object], step: int) -> None:
        if self.writer is None:
            return
        for name, value in metrics.items():
            scalar = self._to_scalar(value)
            if scalar is None:
                continue
            self.writer.add_scalar(name, scalar, step)

    def close(self) -> None:
        if self.writer is None:
            return
        self.writer.close()
        self.writer = None
