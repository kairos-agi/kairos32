"""Release names retain completion and file-integrity checks."""
import json
import hashlib
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools/closed_loop_benchmarks'))
from evaluation import g32_runtime


class GeneralistRelease(unittest.TestCase):
    def test_rc50_protocol_binds_actual_release_adapters(self):
        root = ROOT / 'tools/closed_loop_benchmarks/generalist/rc50'
        protocol = json.loads((root / 'experiment.json').read_text())
        self.assertEqual(protocol['checkpoint'], 'model.safetensors')
        for name, expected in protocol['adapter_sha256'].items():
            with self.subTest(adapter=name):
                self.assertEqual(hashlib.sha256((root / name).read_bytes()).hexdigest(), expected)
        perturbation = json.loads((root / 'perturbation.json').read_text())
        self.assertEqual(perturbation['strength_percent'], 0.85)
        self.assertEqual(
            hashlib.sha256((root / 'actionnorm_0p85pct.json').read_bytes()).hexdigest(),
            perturbation['variant_sha256'],
        )

    def test_release_selection_requires_marker_and_complete_tensor_data(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / 'model.safetensors'
            header = json.dumps({'x': {'dtype': 'U8', 'shape': [4], 'data_offsets': [0, 4]}}).encode()
            complete = struct.pack('<Q', len(header)) + header + b'data'
            checkpoint.write_bytes(complete)
            (root / 'inference_config.json').write_text('{}')
            with patch.object(g32_runtime, 'RUN', root), \
                 patch('evaluation.g32_model.checkpoint_schema', return_value={}), \
                 patch('evaluation.semantics.semantic_identity', return_value='fixture'), \
                 patch('evaluation.normalization.normalization_identity', return_value='fixture'):
                with self.assertRaisesRegex(ValueError, 'completion marker'):
                    g32_runtime.checkpoint_receipt(checkpoint)
                marker = root / 'Generalist' / '.complete'
                marker.parent.mkdir()
                marker.write_text('Generalist\n')
                receipt = g32_runtime.choose_checkpoint(root)
                self.assertEqual(receipt['checkpoint'], str(checkpoint.resolve()))
                self.assertIsNone(receipt['step'])
                checkpoint.write_bytes(complete[:-1])
                with self.assertRaisesRegex(ValueError, 'incomplete'):
                    g32_runtime.checkpoint_receipt(checkpoint)
