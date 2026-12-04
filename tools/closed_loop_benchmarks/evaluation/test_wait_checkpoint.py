import json
from pathlib import Path
import struct
import tempfile
import unittest
from evaluation.wait_checkpoint import complete_signature

class CheckpointTest(unittest.TestCase):
    def test_missing_truncated_complete_and_extra_bytes(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'step-30000-ema.safetensors'
            self.assertIsNone(complete_signature(p))
            h=json.dumps({'weight':{'dtype':'F32','shape':[1],'data_offsets':[0,4]}}).encode()
            p.write_bytes(struct.pack('<Q',len(h))+h+b'\0\0')
            self.assertIsNone(complete_signature(p))
            p.write_bytes(struct.pack('<Q',len(h))+h+b'\0'*4)
            self.assertIsNotNone(complete_signature(p))
            with p.open('ab') as f:f.write(b'\0')
            self.assertIsNone(complete_signature(p))

    def test_invalid_json_and_gapped_offsets(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'x'
            p.write_bytes(struct.pack('<Q',3)+b'bad')
            self.assertIsNone(complete_signature(p))
            h=json.dumps({'w':{'data_offsets':[2,4]}}).encode()
            p.write_bytes(struct.pack('<Q',len(h))+h+b'\0'*4)
            self.assertIsNone(complete_signature(p))

if __name__=='__main__':unittest.main()
