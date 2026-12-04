import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/closed_loop_benchmarks"))
from evaluation.numerics import (
    install_profile, requested_identity, assert_execution_identity,
)


class Autotuner:
    def __init__(self):
        self.configs = [SimpleNamespace(kwargs={"BK": 64}, num_warps=4, num_stages=2)]
        self.cache = {"previous": "untouched"}


class EvaluationNumericsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        source = self.root / "kernel.py"
        source.write_text("# frozen kernel source\n")
        self.kernel = Autotuner()
        self.module = SimpleNamespace(__file__=str(source), kernel=self.kernel)
        self.key = "(32, 128, 'torch.bfloat16')"
        self.profile = dict(
            torch="2.6.0+cu126", cuda="12.6", capability=[8, 0],
            kernels={"fla.ops.example.kernel": dict(
                source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                configs={self.key: dict(kwargs={"BK": 64}, num_warps=4, num_stages=2)},
            )},
        )
        self.torch = SimpleNamespace(
            __version__="2.6.0+cu126",
            version=SimpleNamespace(cuda="12.6"),
            cuda=SimpleNamespace(get_device_capability=lambda _: (8, 0)),
        )

    def install(self):
        path = self.root / "profile.json"
        path.write_text(json.dumps(self.profile))
        with patch.dict(sys.modules, {"torch": self.torch}), patch(
            "evaluation.numerics.importlib.import_module", return_value=self.module
        ):
            return install_profile(path)

    def test_cached_selection_and_unknown_key_rejection(self):
        identity = self.install()
        key = (32, 128, "torch.bfloat16")
        self.assertIn(key, self.kernel.cache)
        self.assertIs(self.kernel.cache[key], self.kernel.configs[0])
        self.assertEqual(identity["kernels"], 1)
        self.assertEqual(len(identity["profile_sha256"]), 64)
        with self.assertRaisesRegex(RuntimeError, "does not cover"):
            (40, 128, "torch.bfloat16") in self.kernel.cache

    def test_runtime_mismatch_preserves_existing_cache(self):
        self.profile["capability"] = [9, 0]
        with self.assertRaisesRegex(ValueError, "capability mismatch"):
            self.install()
        self.assertEqual(self.kernel.cache, {"previous": "untouched"})

    def test_later_invalid_source_does_not_partially_apply_profile(self):
        invalid = dict(self.profile["kernels"]["fla.ops.example.kernel"])
        invalid["source_sha256"] = "0" * 64
        self.profile["kernels"]["fla.ops.other.kernel"] = invalid
        with self.assertRaisesRegex(ValueError, "source changed"):
            self.install()
        self.assertEqual(self.kernel.cache, {"previous": "untouched"})

    def test_missing_configuration_cannot_fall_back_to_autotuning(self):
        self.profile["kernels"]["fla.ops.example.kernel"]["configs"][self.key]["num_warps"] = 8
        with self.assertRaisesRegex(ValueError, "missing or ambiguous"):
            self.install()
        self.assertEqual(self.kernel.cache, {"previous": "untouched"})

    def test_receipt_and_installed_service_identity_agree(self):
        identity = self.install()
        with patch.dict("os.environ", {"KAIROS_EVAL_KERNEL_PROFILE": str(self.root / "profile.json")}):
            self.assertEqual(requested_identity(), identity)
            assert_execution_identity({"numerical_execution": identity})
            with self.assertRaisesRegex(ValueError, "numerical_execution"):
                assert_execution_identity({})
            self.profile["capability"] = [9, 0]
            (self.root / "profile.json").write_text(json.dumps(self.profile))
            with self.assertRaisesRegex(ValueError, "numerical_execution"):
                assert_execution_identity({"numerical_execution": identity})

    def test_unconfigured_client_rejects_configured_service(self):
        with patch.dict("os.environ", {"KAIROS_EVAL_KERNEL_PROFILE": ""}):
            self.assertIsNone(requested_identity())
            assert_execution_identity({})
            with self.assertRaisesRegex(ValueError, "numerical_execution"):
                assert_execution_identity({"numerical_execution": {"profile_sha256": "other"}})


if __name__ == "__main__":
    unittest.main()
