"""Release workflow regressions: CPU only, no model weights or network downloads."""
import functools
import gzip
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import shlex
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
import venv
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from asset_files import configure_robotwin, extract_cached_zip, extract_zip, verify
from patch_apex import patch_source


def cli(*args, **kwargs):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    env.update(kwargs.pop('env', {}))
    return subprocess.run([str(a) for a in args], text=True, capture_output=True, env=env, **kwargs)


def record(data):
    return dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


class ReleaseWorkflows(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="kairos workflow's ")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()

    def test_reuse_preserves_venv_and_arguments(self):
        source = self.root / 'original env'
        venv.EnvBuilder(with_pip=False).create(source)
        python = source / 'bin/python'
        site = Path(cli(python, '-c', 'import sysconfig; print(sysconfig.get_path("purelib"))').stdout.strip())
        (site / 'unique_probe.py').write_text('value = 42\n')
        target = self.root / 'forwarded/bin/python'
        made = cli(sys.executable, ROOT / 'scripts/reuse_model_python.py', python, target)
        self.assertEqual(made.returncode, 0, made.stderr)
        result = cli(target, '-c', 'import sys, unique_probe, json; print(json.dumps([sys.prefix,unique_probe.value,sys.argv[1:]]))', 'a b', "quote's")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), [str(source), 42, ['a b', "quote's"]])
        again = cli(sys.executable, ROOT / 'scripts/reuse_model_python.py', python, target)
        self.assertNotEqual(again.returncode, 0)

    def test_hf_download_uses_managed_python_without_global_cli(self):
        module = self.root / 'huggingface_hub.py'
        module.write_text('import json\n'
            'def hf_hub_download(**kw): print(json.dumps(dict(call="file", **kw)))\n'
            'def snapshot_download(**kw): print(json.dumps(dict(call="snapshot", **kw)))\n')
        managed = self.root / 'env/prefixes/kairos/bin/python'
        managed.parent.mkdir(parents=True)
        managed.write_text('#!/bin/sh\nexec ' + shlex.quote(sys.executable) + ' "$@"\n')
        managed.chmod(0o755)
        for filename, repo_type, expected in [('model.safetensors', 'model', 'file'), ('', 'model', 'snapshot'), ('assets.zip', 'dataset', 'file')]:
            command = 'source "$1"; ENV="$2"; hf_get org/repo "$3" "$4" --repo-type "$5"'
            result = cli('/bin/bash', '-c', command, 'test', ROOT / 'scripts/env.sh', self.root / 'env', filename, self.root / 'dest', repo_type,
                         env={'PATH': '/usr/bin:/bin', 'PYTHONPATH': str(self.root)})
            self.assertEqual(result.returncode, 0, result.stderr)
            data = json.loads(result.stdout)
            self.assertEqual((data['call'], data['repo_type'], data['local_dir']), (expected, repo_type, str(self.root / 'dest')))

    def test_hf_failure_is_not_swallowed(self):
        (self.root / 'huggingface_hub.py').write_text('def hf_hub_download(**kw): raise RuntimeError("download denied")\ndef snapshot_download(**kw): raise RuntimeError("download denied")\n')
        result = cli(sys.executable, ROOT / 'scripts/download_hf.py', 'org/repo', 'file', self.root / 'dest', env={'PYTHONPATH': str(self.root)})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('download denied', result.stderr)

    def test_local_model_paths_with_spaces_round_trip(self):
        repo = self.root / 'minimal repo'
        (repo / 'scripts').mkdir(parents=True)
        for name in ['env.sh', 'get_models.sh', 'install_eval_weight.py', 'download_models.py']:
            (repo / 'scripts' / name).write_bytes((ROOT / 'scripts' / name).read_bytes())
        models = self.root / 'local models'
        models.mkdir()
        weight = models / 'model.safetensors'; weight.write_bytes(struct.pack('<Q',2)+b'{}')
        bench=repo/'tools/closed_loop_benchmarks'; bundle=bench/'checkpoints/Generalist'
        module=bench/'evaluation'; module.mkdir(parents=True); bundle.mkdir(parents=True)
        source=ROOT/'tools/closed_loop_benchmarks'
        for name in ('semantics.py','semantic_contract.json'): shutil.copy(source/'evaluation'/name,module/name)
        for name in ('inference_config.json','normalization_manifest.json','binding.json'): shutil.copy(source/'checkpoints/Generalist'/name,bundle/name)
        ref=bundle/'reference.json'; ref.write_text(json.dumps(dict(checkpoint='model.safetensors',checkpoint_bytes=10,sha256=record(weight.read_bytes())['sha256'],portable={'checkpoint_bytes':12},hub={'checkpoint_bytes':11},header_sha256=hashlib.sha256(b'{}').hexdigest())))
        binding=json.loads((bundle/'binding.json').read_text()); binding['run_files']['reference.json']=record(ref.read_bytes())['sha256']; (bundle/'binding.json').write_text(json.dumps(binding))
        vae = models / 'vae.pth'; vae.write_bytes(b'fixture vae')
        encoder = models / 'encoder'; encoder.mkdir(); (encoder / 'config.json').write_text('{}')
        resource = lambda path, folder: dict(repo_id='test/resource', revision='a'*40, directory=folder,
            files=[dict(path=path.name, size=path.stat().st_size, sha256=record(path.read_bytes())['sha256'])])
        lock = dict(schema_version=1, profiles={'generalist':['generalist','text_encoder','vae']}, resources={
            'generalist':resource(weight,'Generalist'), 'text_encoder':resource(encoder/'config.json','Qwen'), 'vae':resource(vae,'VAE')})
        (repo/'scripts/models.lock.json').write_text(json.dumps(lock))
        result = cli('bash', repo / 'scripts/get_models.sh', env={
            'KAIROS_GENERALIST': str(weight), 'KAIROS_VAE': str(vae), 'KAIROS_TEXT_ENCODER': str(encoder)})
        self.assertEqual(result.returncode, 0, result.stderr)
        envfile = repo / 'tools/closed_loop_benchmarks/env/models.env'
        loaded = cli('bash', '-c', 'source "$1"; printf "%s\\n" "$KAIROS_TEXT_ENCODER" "$KAIROS_VAE"', 'test', envfile)
        self.assertEqual(loaded.stdout.splitlines(), [str(repo/'checkpoints/Qwen'), str(repo/'checkpoints/VAE/vae.pth')])
        placed = repo / 'tools/closed_loop_benchmarks/checkpoints/Generalist/model.safetensors'
        self.assertEqual(placed.read_bytes(), weight.read_bytes())
        # A rerun without the original source reuses the installed checkpoint offline and restores the marker.
        (bundle/'Generalist/.complete').unlink(); hidden = models/'moved away'; weight.rename(hidden)
        rerun = cli('bash', repo / 'scripts/get_models.sh', env={'KAIROS_VAE': str(vae), 'KAIROS_TEXT_ENCODER': str(encoder)})
        self.assertEqual(rerun.returncode, 0, rerun.stderr); self.assertIn('Reusing installed Generalist', rerun.stderr)
        self.assertEqual((bundle/'Generalist/.complete').read_text(), 'Generalist\n'); hidden.rename(weight)
        placed.unlink(); (bundle/'Generalist/.complete').unlink(); weight.write_bytes(b'wrong')
        refused=cli('bash',repo/'scripts/get_models.sh',env={'KAIROS_GENERALIST':str(weight)})
        self.assertNotEqual(refused.returncode,0); self.assertFalse(placed.exists()); self.assertFalse((bundle/'Generalist/.complete').exists())

    def test_asset_copy_and_configure_for_relocated_root(self):
        files, template, target = self.template_inventory()
        source_root = self.root / 'old/RoboTwin'
        (source_root / template).parent.mkdir(parents=True)
        (source_root / template).write_bytes((self.root / template).read_bytes())
        configure_robotwin(source_root, files)
        inventory = self.root / 'inventory.json.gz'
        with gzip.open(inventory, 'wt') as f:
            json.dump({'RoboTwin': {'files': files}}, f)
        destination = self.root / 'new'
        args = ['--inventory', inventory, '--root', destination, '--sources', 'RoboTwin']
        result = cli(sys.executable, ROOT / 'scripts/asset_files.py', 'copy', *args, '--from-root', source_root.parent)
        self.assertEqual(result.returncode, 0, result.stderr)
        result = cli(sys.executable, ROOT / 'scripts/asset_files.py', 'configure-robotwin', *args)
        self.assertEqual(result.returncode, 0, result.stderr)
        result = cli(sys.executable, ROOT / 'scripts/asset_files.py', 'verify', *args)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(str(destination / 'RoboTwin'), (destination / 'RoboTwin' / target).read_text())

    def test_unknown_apex_source_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Unsupported Apex source'):
            patch_source(b'unsupported source')

    def template_inventory(self):
        relative = 'assets/embodiments/robot/curobo_tmp.yml'
        target = relative.replace('_tmp.yml', '.yml')
        data = b'root: ${ASSETS_PATH}/assets\nother: $ASSETS_PATH/mesh\n'
        (self.root / relative).parent.mkdir(parents=True)
        (self.root / relative).write_bytes(data)
        return {relative: record(data), target: record(b'old deployment path')}, relative, target

    def test_generated_config_accepts_new_root_but_rejects_tampering(self):
        files, template, target = self.template_inventory()
        configure_robotwin(self.root, files)
        self.assertEqual(verify(self.root, 'RoboTwin', files), [])
        (self.root / target).write_text('wrong path\n')
        self.assertEqual(verify(self.root, 'RoboTwin', files), [target])
        (self.root / template).write_text('changed template\n')
        with self.assertRaises(ValueError):
            configure_robotwin(self.root, files)

    def test_missing_static_assets_remain_failures(self):
        files = {'missing.xml': record(b'<mujoco/>'), 'empty.xml': record(b'')}
        self.assertEqual(set(verify(self.root, 'robocasa50', files)), set(files))
        (self.root / 'missing.xml').write_bytes(b'')
        self.assertIn('missing.xml', verify(self.root, 'robocasa50', files))

    def test_zip_extract_rejects_traversal_before_writing(self):
        archive = self.root / 'invalid.zip'
        with zipfile.ZipFile(archive, 'w') as z:
            z.writestr('valid.txt', 'good')
            z.writestr('../outside.txt', 'bad')
        with self.assertRaises(ValueError):
            extract_zip(archive, self.root / 'out')
        self.assertFalse((self.root / 'out/valid.txt').exists())
        self.assertFalse((self.root / 'outside.txt').exists())

    def test_zip_extract_rejects_symlinks(self):
        archive = self.root / 'link.zip'
        with zipfile.ZipFile(archive, 'w') as z:
            info = zipfile.ZipInfo('link')
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
            z.writestr(info, '../outside')
        with self.assertRaises(ValueError):
            extract_zip(archive, self.root / 'out')

    def test_robocasa_fetches_all_registry_groups_without_prompts(self):
        source = self.root / 'source'
        registry = {}
        for name in ['textures', 'fixtures', 'objaverse', 'aigen_objs', 'generative_textures']:
            archive = self.root / (name + '.zip')
            with zipfile.ZipFile(archive, 'w') as z:
                z.writestr(name + '/asset.txt', name)
            registry[name] = dict(url=archive.as_uri(), folder=str(source / 'assets' / name))
        script = source / 'robocasa/scripts/download_kitchen_assets.py'
        script.parent.mkdir(parents=True)
        script.write_text('DOWNLOAD_ASSET_REGISTRY = ' + repr(registry) + '\n')
        result = cli(sys.executable, ROOT / 'scripts/download_robocasa_assets.py', source, self.root / 'cache', stdin=subprocess.DEVNULL)
        self.assertEqual(result.returncode, 0, result.stderr)
        for name in registry:
            self.assertEqual((source / 'assets' / name / 'asset.txt').read_text(), name)
        # Cached archives are reused even if the network/source archive has disappeared.
        for name in registry:
            (self.root / (name + '.zip')).unlink()
        result = cli(sys.executable, ROOT / 'scripts/download_robocasa_assets.py', source, self.root / 'cache', stdin=subprocess.DEVNULL)
        self.assertEqual(result.returncode, 0, result.stderr)

    def robocasa_registry(self, url):
        source = self.root / 'source'
        script = source / 'robocasa/scripts/download_kitchen_assets.py'
        script.parent.mkdir(parents=True, exist_ok=True)
        script.write_text('DOWNLOAD_ASSET_REGISTRY = ' + repr({
            'textures': dict(url=url, folder=str(source / 'assets/textures'))}) + '\n')
        return source

    def test_robocasa_restarts_when_range_is_ignored_or_rejected(self):
        web = self.root / 'web'; web.mkdir()
        archive = web / 'asset.zip'
        with zipfile.ZipFile(archive, 'w') as z:
            z.writestr('textures/asset.txt', 'recovered')
        for response in [200, 416]:
            with self.subTest(range_response=response):
                requests = []
                class Handler(SimpleHTTPRequestHandler):
                    def do_GET(self):
                        requests.append(self.headers.get('Range'))
                        if self.headers.get('Range') and response == 416:
                            self.send_response(416); self.end_headers(); return
                        return super().do_GET()
                    def log_message(self, *args):
                        pass
                server = ThreadingHTTPServer(('127.0.0.1', 0), functools.partial(Handler, directory=str(web)))
                thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
                try:
                    source = self.robocasa_registry(f'http://127.0.0.1:{server.server_port}/asset.zip')
                    cache = self.root / f'cache-{response}'; cache.mkdir()
                    (cache / 'textures.zip.part').write_bytes(archive.read_bytes()[:20])
                    result = cli(sys.executable, ROOT / 'scripts/download_robocasa_assets.py', source, cache)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(requests, ['bytes=20-', None])
                    self.assertEqual((source / 'assets/textures/asset.txt').read_text(), 'recovered')
                    self.assertFalse((cache / 'textures.zip.part').exists())
                finally:
                    server.shutdown(); server.server_close(); thread.join()

    def test_robocasa_recovers_invalid_final_cache(self):
        archive = self.root / 'download.zip'
        with zipfile.ZipFile(archive, 'w') as z:
            z.writestr('textures/asset.txt', 'correct')
        source = self.robocasa_registry(archive.as_uri())
        cache = self.root / 'cache'; cache.mkdir()
        (cache / 'textures.zip').write_bytes(b'corrupt cache')
        result = cli(sys.executable, ROOT / 'scripts/download_robocasa_assets.py', source, cache)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((source / 'assets/textures/asset.txt').read_text(), 'correct')
        self.assertEqual((cache / 'textures.zip').read_bytes(), archive.read_bytes())

    def test_robocasa_reuses_completed_partial_before_rename(self):
        source = self.robocasa_registry((self.root / 'missing-remote.zip').as_uri())
        cache = self.root / 'cache'; cache.mkdir()
        with zipfile.ZipFile(cache / 'textures.zip.part', 'w') as z:
            z.writestr('textures/asset.txt', 'already downloaded')
        result = cli(sys.executable, ROOT / 'scripts/download_robocasa_assets.py', source, cache)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((source / 'assets/textures/asset.txt').read_text(), 'already downloaded')
        self.assertTrue((cache / 'textures.zip').is_file())

    def test_cached_zip_retry_is_bounded(self):
        archive = self.root / 'broken.zip'
        calls = []
        def download():
            calls.append(True)
            archive.write_bytes(b'broken response')
        with self.assertRaises(zipfile.BadZipFile):
            extract_cached_zip(archive, self.root / 'out', download)
        self.assertEqual(len(calls), 2)
        self.assertFalse(archive.exists())

    def test_corrupt_deflate_cache_is_downloaded_again(self):
        archive = self.root / 'deflate.zip'
        with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as z:
            z.writestr('asset.txt', 'content' * 1000)
        valid = archive.read_bytes()
        corrupt = bytearray(valid)
        offset = 30 + struct.unpack_from('<H', corrupt, 26)[0] + struct.unpack_from('<H', corrupt, 28)[0]
        corrupt[offset] = 255  # Invalid DEFLATE block, raised as zlib.error rather than BadZipFile.
        archive.write_bytes(corrupt)
        calls = []
        def download():
            calls.append(True)
            archive.write_bytes(valid)
        extract_cached_zip(archive, self.root / 'out', download)
        self.assertEqual(len(calls), 1)
        self.assertEqual((self.root / 'out/asset.txt').read_text(), 'content' * 1000)

    def test_cached_zip_does_not_retry_unsafe_paths(self):
        archive = self.root / 'unsafe.zip'
        with zipfile.ZipFile(archive, 'w') as z:
            z.writestr('../outside', 'unsafe')
        with self.assertRaises(ValueError):
            extract_cached_zip(archive, self.root / 'out', lambda: self.fail('must not redownload unsafe input'))
        self.assertTrue(archive.exists())
        self.assertFalse((self.root / 'outside').exists())

    def test_robotwin_downloads_all_groups_and_recovers_bad_cache(self):
        fixtures = self.root / 'fixtures'; fixtures.mkdir()
        cache = self.root / 'cache'; cache.mkdir()
        for name in ['background_texture', 'embodiments', 'objects']:
            with zipfile.ZipFile(fixtures / (name + '.zip'), 'w') as z:
                z.writestr(name + '/asset.txt', name)
        (cache / 'objects.zip').write_bytes(b'corrupt cached objects')
        module = self.root / 'huggingface_hub.py'
        module.write_text('from pathlib import Path\nimport shutil\n'
            'def hf_hub_download(repo_id, filename, repo_type, local_dir):\n'
            ' assert repo_id == "TianxingChen/RoboTwin2.0" and repo_type == "dataset"\n'
            ' shutil.copyfile(Path(' + repr(str(fixtures)) + ') / filename, Path(local_dir) / filename)\n')
        destination = self.root / 'assets'
        result = cli(sys.executable, ROOT / 'scripts/download_robotwin_assets.py', destination, cache,
                     env={'PYTHONPATH': str(self.root)})
        self.assertEqual(result.returncode, 0, result.stderr)
        for name in ['background_texture', 'embodiments', 'objects']:
            self.assertEqual((destination / name / 'asset.txt').read_text(), name)

    def test_robocasa_download_failure_propagates(self):
        source = self.root / 'source'
        script = source / 'robocasa/scripts/download_kitchen_assets.py'
        script.parent.mkdir(parents=True)
        script.write_text('DOWNLOAD_ASSET_REGISTRY = ' + repr({'missing': dict(url=(self.root / 'absent.zip').as_uri(), folder=str(source / 'assets/missing'))}) + '\n')
        result = cli(sys.executable, ROOT / 'scripts/download_robocasa_assets.py', source, self.root / 'cache', stdin=subprocess.DEVNULL)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.root / 'cache/missing.zip').exists())

    def simulation_report(self, reference, quick=0, with_jobs=True):
        run = self.root / 'results/run'
        (run / 'libero').mkdir(parents=True, exist_ok=True)
        receipt=dict(checkpoint='fixture',evaluation_protocol='fixture')
        jobs=[dict(benchmark='libero',key=str(i),episodes=1) for i in range(quick or 2000)]
        if with_jobs:
            for job in jobs:
                (run/'libero'/(job['key']+'.jsonl')).write_text(json.dumps(dict(**receipt,benchmark='libero',success=False))+'\n')
        marker = 'debug-complete.json' if quick else 'complete.json'
        manifest=run/'manifest.json'; manifest.write_text(json.dumps(dict(**receipt,shard_count=1,shard_index=0,jobs=jobs)))
        (run/marker).write_text(json.dumps(dict(**receipt,shard_count=1,shard_index=0,manifest_sha256=record(manifest.read_bytes())['sha256'],benchmarks={'libero': {'episodes':len(jobs),'successes':0}})))
        expected = self.root / 'expected.json'
        expected.write_text(json.dumps({f'quick-{quick}' if quick else 'full': reference}))
        output = self.root / 'report.json'
        result = cli(sys.executable, ROOT / 'scripts/report.py', '--benchmark', 'libero', '--results', run.parent,
                     '--quick', quick, '--expected', expected, '--output', output)
        return result, json.loads(output.read_text()) if output.exists() else None

    def test_report_rejects_episode_from_another_numerical_profile(self):
        result, _ = self.simulation_report(None, quick=1)
        self.assertEqual(result.returncode, 0, result.stderr)
        run = self.root / 'results/run'
        identity = dict(protocol='fixed_triton_configurations_v1', profile_sha256='1'*64)
        manifest_path = run/'manifest.json'
        manifest = json.loads(manifest_path.read_text())
        manifest['checkpoint_receipt'] = dict(numerical_execution=identity)
        manifest_path.write_text(json.dumps(manifest))
        marker_path = run/'debug-complete.json'
        marker = json.loads(marker_path.read_text())
        marker['manifest_sha256'] = record(manifest_path.read_bytes())['sha256']
        marker_path.write_text(json.dumps(marker))
        args = (sys.executable, ROOT/'scripts/report.py', '--benchmark', 'libero',
                '--results', run.parent, '--quick', 1, '--output', self.root/'report.json')
        result = cli(*args)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Numerical execution identity differs', result.stderr)
        row_path = run/'libero/0.jsonl'
        row = json.loads(row_path.read_text())
        row['numerical_execution'] = identity
        row_path.write_text(json.dumps(row)+'\n')
        result = cli(*args)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_full_missing_and_legacy_references_do_not_crash_or_pass(self):
        for reference in [None, 'TODO: results pending']:
            with self.subTest(reference=reference):
                result, out = self.simulation_report(reference)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(out['comparison_with_expected']['status'], 'reference_unavailable')
                self.assertIsNone(out['comparison_with_expected']['passed'])

    def test_failed_rollouts_are_not_reported_as_accepted(self):
        ref = {'groups': {'all': dict(success_rate=100, episodes=8, successes=8)}}
        result, out = self.simulation_report(ref, quick=8)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(out['groups']['all']['successes'], 0)
        self.assertEqual(out['comparison_with_expected']['status'], 'not_evaluated')
        self.assertIsNone(out['comparison_with_expected']['passed'])

    def test_two_shards_must_be_complete_and_disjoint(self):
        from report import aggregate
        markers=[]
        for idx in range(2):
            run=self.root/f'run-shard{idx}of2'; (run/'libero').mkdir(parents=True)
            row=dict(checkpoint='ckpt',evaluation_protocol='protocol',benchmark='libero',success=bool(idx))
            (run/'libero'/f'{idx}.jsonl').write_text(json.dumps(row))
            common=dict(checkpoint='ckpt',evaluation_protocol='protocol',shard_index=idx,shard_count=2)
            mp=run/'manifest.json'; mp.write_text(json.dumps(dict(**common,jobs=[dict(benchmark='libero',key=str(idx),episodes=1)])))
            marker=run/'debug-complete.json'; marker.write_text(json.dumps(dict(**common,manifest_sha256=record(mp.read_bytes())['sha256'],benchmarks={'libero':dict(episodes=1,successes=idx)}))); markers.append(marker)
        self.assertEqual(aggregate(markers,'libero',2)['all']['successes'],1)
        with self.assertRaisesRegex(ValueError,'Missing shards'): aggregate(markers[:1],'libero',2)
        with self.assertRaisesRegex(ValueError,'Duplicate'): aggregate(markers+markers,'libero',2)

    def test_empty_results_are_an_error(self):
        result, _ = self.simulation_report(None, with_jobs=False)
        self.assertNotEqual(result.returncode, 0)

    def test_base_openloop_writes_metrics(self):
        # Inject predictions only (the recorded actions); run the published CLI and check what it writes.
        code = '''import json,runpy,sys,types
from pathlib import Path
import numpy as np
base=Path(sys.argv[1]); output=sys.argv[2]
d=np.load(base/'input/windows.npz')
class Policy:
 def __init__(self,*a,**kw): self.i=0
 def predict(self,**kw):
  out={'eef_pose.left':d['gt_eef_target'][self.i].copy(),'gripper.left':d['gt_gripper_open'][self.i].copy()};self.i+=1
  return {'fields':out}
m=types.ModuleType('kairos.inference.policy');m.KairosPolicy=Policy
sys.modules['kairos.inference.policy']=m
sys.argv=[str(base/'run.py'),'--output',output]
runpy.run_path(str(base/'run.py'),run_name='__main__')
'''
        output = self.root / 'base_openloop'
        result = cli(sys.executable, '-c', code, ROOT / 'examples/base_openloop_libero', output)
        self.assertEqual(result.returncode, 0, result.stderr)
        metrics = json.loads((output / 'metrics.json').read_text())
        self.assertNotIn('comparison_with_expected', metrics)
        self.assertAlmostEqual(metrics['error_vs_recorded_actions']['l1'], 0.0, places=6)
        self.assertTrue((output / 'predictions.npz').is_file())

    def test_quick_selection_matches_pinned_scheduler(self):
        sys.path.insert(0, str(ROOT / 'tools/closed_loop_benchmarks'))
        self.addCleanup(sys.path.pop, 0)
        from evaluation.full_suite import jobs
        from evaluation.frame31_balanced import shard_jobs
        for name in ['libero', 'libero_plus', 'robotwin']:
            queue = shard_jobs([j for j in jobs() if j['benchmark'] == name], 1, 0)[:8]
            actual = [dict(key=j['key'], episodes=1 if name == 'robotwin' else j['episodes']) for j in queue]
            declared = json.loads((ROOT / 'examples' / name / 'input/protocol.json').read_text())['quick_mode']['selection']
            self.assertEqual(actual, declared, name)
        smoke = json.loads((ROOT / 'examples/robocasa50/input/protocol.json').read_text())['quick_mode']
        self.assertEqual((smoke['protocol'], smoke['scene'], smoke['constructor_seed'], smoke['seed'], smoke['max_steps']),
                         ('rldx_reference_case', [2, 2], 42, 231, 720))
        from generalist.robotwin_tail_chunks import expand_robotwin_jobs
        parent = shard_jobs([j for j in jobs() if j['benchmark']=='robotwin'],1,0)[0]
        replay = expand_robotwin_jobs([parent],chunk_size=1)[0]
        self.assertEqual((replay['runner'],replay['episode_seeds'],replay['episode_index_start']),
                         ('robotwin_chunk',[100026],0))



if __name__ == '__main__':
    unittest.main()
