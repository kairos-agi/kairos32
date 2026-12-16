import hashlib
import json
from pathlib import Path
import re
import struct
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'scripts'))
from install_eval_weight import install, verify
from use_eval_runtime import attach


def artifact(header, body):
    data=json.dumps(header,sort_keys=True,separators=(',',':')).encode();data+=b' '*(-len(data)%8)
    return struct.pack('<Q',len(data))+data+body


def identity(data): return dict(sha256=hashlib.sha256(data).hexdigest(),checkpoint_bytes=len(data))


class ExternalEvaluation(unittest.TestCase):
    def test_hub_is_linked_unchanged_and_corruption_rejected(self):
        header = {'__metadata__': {'format': 'pt'}, 'x': dict(shape=[4], dtype='U8', data_offsets=[0, 4])}
        hub = artifact(header, b'data')
        ref = dict(checkpoint='weight', **identity(hub))
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'release'
            output = Path(directory) / 'weight'
            source.write_bytes(hub)
            install(source, output, ref)
            self.assertTrue(output.samefile(source))
            self.assertEqual(source.read_bytes(), hub)
            verify(output, ref)
            output.unlink();source.write_bytes(hub[:-1]+b'!');
            with self.assertRaisesRegex(ValueError,'SHA-256'):install(source,output,ref)
            self.assertFalse(output.exists()); self.assertEqual(list(Path(directory).iterdir()),[source])

    def test_external_mount_keeps_old_results_and_cache_out(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d).resolve(); bench=root/'bench'; ext=root/'external runtime';(bench/'simulators').mkdir(parents=True);(bench/'simulators/activate.sh').write_text('fixture')
            for f in ('prefixes/kairos/bin/python','runtimes/python310/bin/python3'):
                target=ext/f;target.parent.mkdir(parents=True);target.touch();target.chmod(0o755)
            for n in ('tools','results','cache'):(ext/n).mkdir()
            attach(bench,ext,'robocasa50',True);self.assertFalse((bench/'env').exists());attach(bench,ext,'robocasa50');attach(bench,ext,'robocasa50');self.assertEqual((bench/'env/tools').resolve(),ext/'tools');self.assertFalse((bench/'env/results').exists());(bench/'env/cache').symlink_to(ext/'cache');
            with self.assertRaisesRegex(ValueError,'deployment'):attach(bench,ext,'robocasa50')

    def test_embedded_server_readiness_python_compiles(self):
        launcher=ROOT/'tools/closed_loop_benchmarks/generalist/rc50/launch.sh'; src=re.search(r"<<'PY'\n(.*?)^PY$",launcher.read_text(),re.S|re.M).group(1);compile(src,str(launcher),'exec')
