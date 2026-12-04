"""Fetch pinned simulator sources, apply audited patches, and verify file hashes.

Python 3.10+; dependency installation requires Linux x86_64 and CUDA 12.6 for cuRobo.
This does not install the model service or large downloadable scene assets.
"""
import argparse
import hashlib
import gzip
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tarfile
import urllib.request

HERE = Path(__file__).resolve().parent
LOCK = json.loads((HERE / 'sources.lock.json').read_text())
ENV_SOURCES = {'libero': 'LIBERO', 'robocasa50': 'robocasa50',
               'robotwin': 'curobo'}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def verify(root, files):
    errors = [name for name, expected in files.items()
              if not (root / name).is_file() or digest(root / name) != expected]
    if errors:
        raise RuntimeError(f'{root}: {len(errors)} missing/changed files: {errors[:12]}')
    return len(files)


def download(url, expected, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or digest(path) != expected:
        temp = path.with_suffix(path.suffix + '.partial')
        print('Downloading', url, flush=True)
        urllib.request.urlretrieve(url, temp)
        if digest(temp) != expected:
            raise RuntimeError('Download checksum mismatch: ' + url)
        temp.replace(path)
    return path


def extract(archive, target):
    """Strip the archive root; reject links, traversal and special files."""
    with tarfile.open(archive) as tar:
        for member in tar:
            parts = PurePosixPath(member.name).parts
            if not parts or member.name.startswith('/') or '..' in parts:
                raise ValueError('Unsafe archive path: ' + member.name)
            relative = Path(*parts[1:])
            if not relative.parts:
                continue
            out = target / relative
            if member.isdir():
                out.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                out.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as src, out.open('wb') as dst:
                    shutil.copyfileobj(src, dst)
                out.chmod(member.mode & 0o777)
            else:
                raise ValueError('Unsupported archive entry: ' + member.name)


def patch(root, relative):
    if relative:
        subprocess.run(['patch', '--batch', '-p1', '-i', str(HERE / relative)],
                       cwd=root, check=True)


def sources(root, cache, check_only):
    count = 0
    for name, info in LOCK['sources'].items():
        target = root / 'sources' / name
        if not target.exists() and not check_only:
            archive = download(info['archive_url'], info['archive_sha256'],
                               cache / (name + '.tar.gz'))
            staging = target.with_name(name + '.staging')
            if staging.exists():
                raise RuntimeError('Remove incomplete staging directory first: ' + str(staging))
            staging.mkdir(parents=True)
            extract(archive, staging)
            patch(staging, info['patch'])
            verify(staging, info['files'])
            staging.rename(target)
        count += verify(target, info['files'])
        print('Verified source', name, flush=True)
    return count


def packages(root, cache, names, install, python):
    for name in names:
        prefix = root / 'prefixes' / name
        exe = prefix / 'bin/python'
        if install:
            if prefix.exists():
                raise RuntimeError('Refusing to overwrite existing environment: ' + str(prefix))
            subprocess.run([python, '-m', 'venv', str(prefix)], check=True)
            subprocess.run([str(exe), '-c', 'import sys; assert sys.version_info[:3] == (3,10,19), sys.version'], check=True)
            # The lock records the existing environment, including transitive packages.
            # Do not re-resolve or silently upgrade it. Build helpers are already locked.
            subprocess.run([str(exe), '-m', 'pip', 'install', '--no-deps', '-r',
                            str(HERE / 'locks' / (name + '.txt'))], check=True)
            for wheel in LOCK['packages'][name]['wheels']:
                path = download(wheel['url'], wheel['sha256'], cache / wheel['filename'])
                subprocess.run([str(exe), '-m', 'pip', 'install', '--no-deps',
                                '--force-reinstall', str(path)], check=True)
            env = os.environ.copy()
            if name == 'robotwin':
                env['SETUPTOOLS_SCM_PRETEND_VERSION_FOR_NVIDIA_CUROBO'] = '0.7.6'
                env.setdefault('CUDA_HOME', str(root / 'tools/cuda_126'))
            subprocess.run([str(exe), '-m', 'pip', 'install', '--no-deps',
                            '--no-build-isolation', '-e', str(root / 'sources' / ENV_SOURCES[name])],
                           env=env, check=True)
        site = Path(subprocess.check_output([str(exe), '-c',
                    'import sysconfig; print(sysconfig.get_paths()["purelib"])'], text=True).strip())
        if install:
            for wheel in LOCK['packages'][name]['wheels']:
                patch(site, wheel['patch'])
        verify(site, LOCK['packages'][name]['files'])
        expected = json.loads((HERE / 'locks' / (name + '.json')).read_text())['packages']
        code = 'import importlib.metadata as m,json; print(json.dumps({d.metadata["Name"].lower().replace("_","-"):d.version for d in m.distributions()}))'
        actual = json.loads(subprocess.check_output([str(exe), '-c', code], text=True))
        mismatches = [p for p in expected if actual.get(p['name'].lower().replace('_', '-')) != p['version']]
        if mismatches:
            raise RuntimeError(f'{name}: package version mismatch: {mismatches}')
        print('Verified packages and local patches', name, flush=True)


def configure(root):
    for name, source in [('libero', 'LIBERO'), ('libero_plus', 'LIBERO-plus')]:
        base = root / 'sources' / source / 'libero/libero'
        config = root / 'config' / name
        config.mkdir(parents=True, exist_ok=True)
        # JSON is also valid YAML; avoid a bootstrap-time PyYAML dependency.
        (config / 'config.yaml').write_text(json.dumps(dict(
            benchmark_root=str(base), bddl_files=str(base / 'bddl_files'),
            init_states=str(base / 'init_files'), assets=str(base / 'assets'),
            datasets=str(root / 'datasets' / name)), indent=2) + '\n')
    shutil.copyfile(HERE / 'activate.sh', root / 'activate.sh')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--env-root', type=Path, required=True)
    p.add_argument('--cache', type=Path)
    p.add_argument('--verify-only', action='store_true')
    p.add_argument('--install', action='store_true', help='Create all four simulator venvs')
    p.add_argument('--verify-packages', action='store_true')
    p.add_argument('--verify-assets', action='store_true', help='Check asset sizes and text/config hashes against the reference inventory')
    p.add_argument('--python', default='python3.10', help='Python used to create Linux simulator venvs')
    args = p.parse_args()
    if args.verify_only and args.install:
        p.error('--verify-only cannot be combined with --install')
    root = args.env_root.resolve()
    cache = args.cache.resolve() if args.cache else root / 'cache/simulator-downloads'
    count = sources(root, cache, args.verify_only)
    if args.install or args.verify_packages:
        packages(root, cache, ENV_SOURCES, args.install, args.python)
    if args.verify_assets:
        with gzip.open(HERE / 'asset-inventory.json.gz', 'rt') as f:
            inventory = json.load(f)
        # Static files keep their reference hashes; generated RoboTwin configs must match
        # verified templates rendered for this deployment's actual root directory.
        subprocess.run([sys.executable, str(HERE.parents[2] / 'scripts/asset_files.py'),
                        'verify', '--inventory', str(HERE / 'asset-inventory.json.gz'),
                        '--root', str(root / 'sources'), '--sources', *inventory], check=True)
    if not args.verify_only:
        configure(root)
    print(f'Verified {count} reference source files. See README.md for asset installation and GPU validation.')


if __name__ == '__main__':
    main()
