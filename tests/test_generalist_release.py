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
    def test_hub_contract_and_corruption(self):
        import shutil
        from evaluation import semantics, tos_run_contract

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundle = root / 'bundle'
            bundle.mkdir()
            for name in semantics.BINDING['run_files']:
                shutil.copyfile(semantics.RUN / name, bundle / name)
            shutil.copytree(semantics.RUN / 'normalization', bundle / 'normalization')
            checkpoint = root / 'model.safetensors'
            header = {'__metadata__': {'format': 'pt'},
                      'x': {'dtype': 'U8', 'shape': [4], 'data_offsets': [0, 4]}}
            raw = json.dumps(header, sort_keys=True).encode()
            raw += b' ' * (-len(raw) % 8)
            data = struct.pack('<Q', len(raw)) + raw + b'data'
            checkpoint.write_bytes(data)
            reference = bundle / 'reference.json'
            config = json.loads(reference.read_text())
            config.update(checkpoint_bytes=len(data), sha256=hashlib.sha256(data).hexdigest(),
                          header_sha256=hashlib.sha256(raw.rstrip()).hexdigest())
            reference.write_text(json.dumps(config))
            files = dict(semantics.BINDING['run_files'])
            files['reference.json'] = hashlib.sha256(reference.read_bytes()).hexdigest()
            with patch.object(semantics, 'RUN', bundle), patch.object(tos_run_contract, 'RUN', bundle), \
                    patch.dict(semantics.BINDING, run_files=files):
                self.assertEqual(semantics.bound_run(checkpoint), bundle)
                switches = semantics.generalist_config(checkpoint)['switches']
                self.assertTrue(switches['benchmark_input_encoders']['enabled'])
                self.assertEqual(switches['co_denoise_cfg']['visibility'], 'mutual')
                binding = tos_run_contract.normalization_binding(checkpoint)
                self.assertEqual(set(binding['benchmarks']), set(tos_run_contract.SOURCES))
                checkpoint.write_bytes(data[:-1] + b'!')
                with self.assertRaisesRegex(ValueError, 'SHA-256'):
                    semantics.bound_run(checkpoint)
                checkpoint.write_bytes(data)
                (bundle / 'normalization/libero.json').write_text('{}')
                with self.assertRaisesRegex(ValueError, 'statistics: libero'):
                    tos_run_contract.normalization_binding(checkpoint)
                reference.write_text('{}')
                with self.assertRaisesRegex(ValueError, 'Frozen run contract'):
                    semantics.bound_run(checkpoint)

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

    def test_hub_selection_requires_complete_tensor_data_but_no_marker(self):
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
                receipt = g32_runtime.choose_checkpoint(root)
                self.assertEqual(receipt['checkpoint'], str(checkpoint.resolve()))
                self.assertIsNone(receipt['step'])
                checkpoint.write_bytes(complete[:-1])
                with self.assertRaisesRegex(ValueError, 'incomplete'):
                    g32_runtime.checkpoint_receipt(checkpoint)
