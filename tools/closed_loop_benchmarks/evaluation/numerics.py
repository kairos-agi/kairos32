"""Apply a validated evaluation kernel profile before the first prediction.

Triton timing-based configuration selection can change floating-point results
between fresh serving processes. Profiles bind the selected configurations to
their runtime and kernel sources, and reject unprofiled keys.
"""
import ast
import hashlib
import importlib
import json
import os
from pathlib import Path


def profile_identity(raw):
    profile = json.loads(raw)
    return {
        "protocol": "fixed_triton_configurations_v1",
        "profile_sha256": hashlib.sha256(raw).hexdigest(),
        "kernels": len(profile["kernels"]),
        **{key: profile[key] for key in ("torch", "cuda", "capability")},
    }


def requested_identity():
    """Read the requested identity on CPU for receipts and service validation."""
    path = os.environ.get("KAIROS_EVAL_KERNEL_PROFILE")
    return profile_identity(Path(path).read_bytes()) if path else None


def assert_execution_identity(health):
    if health.get("numerical_execution") != requested_identity():
        raise ValueError("G32 service identity mismatch: numerical_execution")


class LockedConfigurations(dict):
    def __init__(self, kernel_name, entries):
        super().__init__(entries)
        self.kernel_name = kernel_name

    def __contains__(self, key):
        if not super().__contains__(key):
            raise RuntimeError(
                f"Evaluation kernel profile does not cover {self.kernel_name} {key!r}; "
                "validate an expanded profile before evaluating this input."
            )
        return True


def _autotuner(value, qualified_name):
    for _ in range(4):
        if type(value).__name__ == "Autotuner":
            return value
        if type(value).__name__ != "Heuristics":
            break
        value = value.fn
    raise ValueError(f"Unsupported evaluation kernel wrapper: {qualified_name}")


def install_profile(path, device=0):
    """Validate the whole profile, then replace caches without timing searches."""
    import torch

    raw = Path(path).read_bytes()
    profile = json.loads(raw)
    runtime = {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "capability": list(torch.cuda.get_device_capability(device)),
    }
    for field, actual in runtime.items():
        if profile.get(field) != actual:
            raise ValueError(
                f"Evaluation kernel profile {field} mismatch: "
                f"expected {profile.get(field)!r}, got {actual!r}"
            )
    kernels = profile.get("kernels")
    if not isinstance(kernels, dict) or not kernels:
        raise ValueError("Evaluation kernel profile has no kernels")
    replacements = []
    for qualified_name, record in kernels.items():
        module_name, symbol = qualified_name.rsplit(".", 1)
        if not module_name.startswith(
            ("fla.", "kairos.pipelines.diffsynth._impl.fla_local.")
        ):
            raise ValueError(f"Unsupported evaluation kernel: {qualified_name}")
        module = importlib.import_module(module_name)
        digest = hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
        if digest != record["source_sha256"]:
            raise ValueError(f"Evaluation kernel source changed: {qualified_name}")
        kernel = _autotuner(getattr(module, symbol), qualified_name)
        configs = record.get("configs")
        if not isinstance(configs, dict) or not configs:
            raise ValueError(f"Evaluation kernel has no configurations: {qualified_name}")
        entries = {}
        for encoded_key, expected in configs.items():
            key = ast.literal_eval(encoded_key)
            if not isinstance(key, tuple):
                raise ValueError(f"Invalid evaluation kernel key: {qualified_name}")
            matches = [
                candidate for candidate in kernel.configs
                if candidate.kwargs == expected["kwargs"]
                and candidate.num_warps == expected["num_warps"]
                and candidate.num_stages == expected["num_stages"]
            ]
            if len(matches) != 1:
                raise ValueError(
                    f"Evaluation kernel configuration is missing or ambiguous: {qualified_name}"
                )
            entries[key] = matches[0]
        replacements.append((kernel, LockedConfigurations(qualified_name, entries)))
    for kernel, cache in replacements:
        kernel.cache = cache
    return profile_identity(raw)
