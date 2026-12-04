"""One model-resource entry point: explicit profile, shared paths and SHA256 verification."""
from __future__ import annotations
import argparse
from contextlib import contextmanager, nullcontext
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess
import sys
import tempfile

REPO = Path(__file__).resolve().parents[1]
DEFAULT_LOCK = Path(__file__).with_name('models.lock.json')


def atomic_write(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name + '.', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            stream.write(text)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def identity(path: Path):
    s = path.stat()
    return dict(device=s.st_dev, inode=s.st_ino, size=s.st_size,
                mtime_ns=s.st_mtime_ns, ctime_ns=s.st_ctime_ns)


def validate_lock(lock):
    if lock.get('schema_version') != 1:
        raise ValueError('Unsupported model lock schema')
    for key, resource in lock['resources'].items():
        if not resource['files']:
            raise ValueError(f'{key}: empty file list')
        paths = [resource['directory']] + [f['path'] for f in resource['files']]
        if any(not p or PurePosixPath(p).is_absolute() or '..' in PurePosixPath(p).parts for p in paths):
            raise ValueError(f'Unsafe model lock path: {key}')
        if resource['revision'] is not None and not re.fullmatch(r'[0-9a-f]{40}', resource['revision']):
            raise ValueError(f'{key}: revision must be an immutable commit or null')
        seen = set()
        for entry in resource['files']:
            if entry['path'] in seen or entry['size'] <= 0 or not re.fullmatch(r'[0-9a-f]{64}', entry['sha256']):
                raise ValueError(f'{key}: invalid file identity')
            if not isinstance(entry.get('optional', False), bool):
                raise ValueError(f'{key}: optional must be a boolean')
            seen.add(entry['path'])
        if all(entry.get('optional') for entry in resource['files']):
            raise ValueError(f'{key}: at least one required file')
    for names in lock['profiles'].values():
        if not names or any(n not in lock['resources'] for n in names):
            raise ValueError('Invalid profile')


class Verifier:
    """Full SHA256 check of every file on every run; no verification cache is kept.

    ``identities`` records the file identity each successful check applies to, so a later
    step that relies on the check can confirm the file was not replaced or rewritten since."""

    def __init__(self):
        self.identities = {}

    def verify(self, path: Path, expected):
        before = identity(path)
        if before['size'] != expected['size']:
            raise ValueError(f'Size mismatch: {path}. Existing files are not overwritten; move the file aside or choose another --root.')
        key = str(path.resolve(strict=True))
        print(f'Verifying SHA256: {path}', flush=True)
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            st = os.fstat(stream.fileno())
            opened = dict(device=st.st_dev, inode=st.st_ino, size=st.st_size, mtime_ns=st.st_mtime_ns, ctime_ns=st.st_ctime_ns)
            if opened != before:
                raise ValueError(f'File changed before verification: {path}')
            for block in iter(lambda: stream.read(16 * 1024 * 1024), b''):
                digest.update(block)
            st = os.fstat(stream.fileno())
            after_fd = dict(device=st.st_dev, inode=st.st_ino, size=st.st_size, mtime_ns=st.st_mtime_ns, ctime_ns=st.st_ctime_ns)
        if before != after_fd or before != identity(path) or key != str(path.resolve(strict=True)):
            raise ValueError(f'File changed during verification: {path}')
        actual = digest.hexdigest()
        if actual != expected['sha256']:
            raise ValueError(f'SHA256 mismatch: {path}. Expected {expected["sha256"]}, got {actual}. Existing files are not overwritten.')
        self.identities[str(path)] = before
        return 'full_sha256'


class Hub:
    def __init__(self, anonymous=False):
        self.token = False if anonymous else None

    def resolve(self, resource):
        if resource['revision']:
            return resource['revision']
        try:
            from huggingface_hub import HfApi
            info = HfApi().model_info(resource['repo_id'], revision='main', files_metadata=True, token=self.token)
        except Exception as exc:
            raise RuntimeError(f'Cannot resolve {resource["repo_id"]}: {type(exc).__name__}. Use an authorized HF account or --generalist-file for the locked local weight.') from exc
        get = lambda obj, key: obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)
        revision = get(info, 'sha')
        if not isinstance(revision, str) or not re.fullmatch(r'[0-9a-f]{40}', revision):
            raise ValueError('Hub did not return an immutable revision')
        siblings = {get(f, 'rfilename'): f for f in get(info, 'siblings') or []}
        for entry in resource['files']:
            remote = siblings.get(entry['path'])
            lfs = get(remote, 'lfs') if remote else None
            if not lfs or get(lfs, 'sha256') != entry['sha256'] or get(lfs, 'size') != entry['size']:
                raise ValueError(f'Published {resource["repo_id"]}/{entry["path"]} differs from the locked release. Update the reviewed lock, not the checkpoint filename.')
        return revision

    def download(self, resource, revision, entry, destination):
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise RuntimeError('Install huggingface_hub==1.8.0 in this Python environment; --plan and --verify-only do not require it.') from exc
        hf_hub_download(repo_id=resource['repo_id'], revision=revision, filename=entry['path'],
                        local_dir=str(destination), token=self.token)


@contextmanager
def download_lock(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.model-download.lock').open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def publish_link(target, source, entries, verifier, directory=False):
    source = source.expanduser().absolute()
    if target.is_symlink() and not target.exists():
        raise ValueError(f'Broken symlink: {target}; remove it explicitly before retrying')
    if target.exists():
        if target.resolve() != source.resolve():
            for entry in entries:
                path = target / entry['path'] if directory else target
                if entry.get('optional') and not path.exists() and not path.is_symlink():
                    continue
                verifier.verify(path, entry)
        return  # Same verified content can already be present; never overwrite it.
    target.parent.mkdir(parents=True, exist_ok=True)
    target.symlink_to(source, target_is_directory=directory)
    print(f'Linked {target} -> {source}. Containers that mount only {target.parent} cannot follow this link; '
          'mount the source as well or run without local overrides.', file=sys.stderr, flush=True)


def linked_component(root, path):
    """First symbolic link strictly below ``root`` down to the file's parent, if any.

    The root itself may be a link (an explicit storage choice); every level of the resource
    directory and of the file's relative path is checked."""
    current = root
    for part in path.relative_to(root).parts[:-1]:
        current = current / part
        if current.is_symlink():
            return current
    return None


def prepare_resources(lock, profile, root, overrides, hub, verify_only=False, link_generalist=True, verifier=None):
    verifier = verifier or Verifier()
    receipt = {'profile': profile, 'root': str(root), 'resources': {}}
    paths = {}
    previous = {}
    prior_path = root / (profile + '.receipt.json')
    if prior_path.is_file():
        try:
            previous = json.loads(prior_path.read_text()).get('resources', {})
        except (OSError, ValueError, AttributeError):
            pass
    for name in lock['profiles'][profile]:
        resource = lock['resources'][name]
        destination = root / resource['directory']
        local = overrides.get(name)
        is_directory = name == 'text_encoder'
        records = []
        resolved_revision = resource['revision']
        prior = previous.get(name, {}) if isinstance(previous, dict) else {}
        if not resolved_revision and not local and isinstance(prior, dict) and prior.get('repo_id') == resource['repo_id']:
            prior_files = prior.get('files', [])
            recorded = [{k: f.get(k) for k in ('path', 'size', 'sha256')} for f in (prior_files if isinstance(prior_files, list) else []) if isinstance(f, dict)]
            locked = [{k: f[k] for k in ('path', 'size', 'sha256')} for f in resource['files']]
            if recorded == locked and re.fullmatch(r'[0-9a-f]{40}', str(prior.get('resolved_revision', ''))):
                resolved_revision = prior['resolved_revision']
        for entry in resource['files']:
            path = (local / entry['path'] if is_directory else local) if local else destination / entry['path']
            downloaded = False
            if not path.is_file():
                link = None if local else linked_component(root, path)
                offline = local or verify_only or link is not None
                if entry.get('optional') and offline and not path.exists() and not path.is_symlink():
                    # Documentation/metadata files are not needed by the model; a runtime-only copy is valid.
                    records.append(dict(path=entry['path'], sha256=entry['sha256'], size=entry['size'], verification='absent_optional'))
                    continue
                if local or verify_only or path.exists() or path.is_symlink():
                    raise FileNotFoundError(f'Missing model file: {path}')
                if link is not None:
                    raise ValueError(f'Incomplete symlinked model directory: {link}; local source files are never downloaded into')
                if resolved_revision is None:
                    resolved_revision = hub.resolve(resource)
                hub.download(resource, resolved_revision, entry, destination)
                downloaded = True
            try:
                method = verifier.verify(path, entry)
            except ValueError:
                if downloaded:  # Only a file fetched by this run is removed; user files are never deleted.
                    path.unlink(missing_ok=True)
                    print(f'Removed the rejected download {path}; rerun to fetch it again.', file=sys.stderr, flush=True)
                raise
            records.append(dict(path=entry['path'], sha256=entry['sha256'], size=entry['size'], verification=method))
        canonical = destination if is_directory else destination / resource['files'][0]['path']
        keep_source = name == 'generalist' and not link_generalist
        if local and not verify_only and not keep_source:
            publish_link(canonical, local, resource['files'], verifier, directory=is_directory)
        paths[name] = local if local and (verify_only or keep_source) else canonical
        receipt['resources'][name] = dict(repo_id=resource['repo_id'], resolved_revision=resolved_revision,
            identity='locked full file SHA256', local_override=bool(local), files=records)
    return paths, receipt


def environment_text(profile, paths):
    values = {'KAIROS_TEXT_ENCODER': paths['text_encoder'], 'KAIROS_VAE': paths['vae']}
    unset = ''
    if profile == 'base':
        values['KAIROS_PRETRAINED'] = paths['base']; unset = 'unset KAIROS_CHECKPOINT\n'
    elif profile == 'generalist':
        values['KAIROS_CHECKPOINT'] = paths['generalist']; unset = 'unset KAIROS_PRETRAINED\n'
    return unset + ''.join('export ' + key + '=' + shlex.quote(str(value)) + '\n' for key, value in values.items())


def generalist_local_identity(lock, source):
    """Accept only the native, portable or Hub identities pinned by the evaluator."""
    reference = json.loads((REPO / 'tools/closed_loop_benchmarks/checkpoints/Generalist/reference.json').read_text())
    size = source.stat().st_size
    for artifact in (reference, reference['portable'], reference['hub']):
        if size == artifact['checkpoint_bytes']:
            lock['resources']['generalist']['files'][0].update(size=size, sha256=artifact['sha256'])
            lock['resources']['generalist']['revision'] = None
            return
    raise ValueError('Unrecognized Generalist checkpoint size')


def install_generalist(source, destination, source_identity):
    # Preserve main's regular-file installation, metadata reconstruction, semantic
    # validation and completion marker. A raw Hub export is not runtime-ready.
    # The caller has already checked the source's full SHA256 against reference.json,
    # so the installer does not hash it a second time. That check is only trusted while
    # the file keeps the identity it had when hashed (device/inode/size/mtime/ctime).
    def unchanged(path, when):
        if identity(path) != source_identity:
            raise ValueError(f'{path} changed after its SHA256 verification ({when}); nothing was marked complete, rerun to verify again')
    destination.parent.mkdir(parents=True, exist_ok=True)
    unchanged(source, 'before installation')
    # Decide before installing: only this mode makes the installer return without hashing the target.
    # A symlink destination is replaced by a freshly verified copy and is not a reuse.
    reused = destination.is_file() and not destination.is_symlink() and source.samefile(destination)
    subprocess.run([sys.executable, str(REPO / 'scripts/install_eval_weight.py'), '--source-verified',
                    str(source), str(destination)], check=True)
    env = dict(os.environ, PYTHONPATH=str(REPO / 'tools/closed_loop_benchmarks'),
               KAIROS_NATIVE_PROFILE='Generalist', PYTHONDONTWRITEBYTECODE='1')
    subprocess.run([sys.executable, '-c',
                    'from evaluation.semantics import bound_run; import sys; bound_run(sys.argv[1])',
                    str(destination)], env=env, check=True)
    if reused:
        # The installer skipped hashing, so the runtime file must still be the hashed one (same inode and stat).
        unchanged(destination, 'before the completion marker')
    atomic_write(destination.parent / 'Generalist/.complete', 'Generalist\n')
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=['base', 'generalist', 'auxiliary'], required=True)
    parser.add_argument('--root', type=Path, default=Path(os.environ.get('KAIROS_MODELS_DIR', REPO / 'checkpoints')))
    parser.add_argument('--manifest', type=Path, default=Path(os.environ.get('KAIROS_MODELS_LOCK', DEFAULT_LOCK)))
    parser.add_argument('--base-file', type=Path, default=os.environ.get('KAIROS_PRETRAINED'))
    parser.add_argument('--generalist-file', type=Path, default=os.environ.get('KAIROS_GENERALIST') or os.environ.get('KAIROS_CHECKPOINT'))
    parser.add_argument('--text-encoder-dir', type=Path, default=os.environ.get('KAIROS_TEXT_ENCODER'))
    parser.add_argument('--vae-file', type=Path, default=os.environ.get('KAIROS_VAE'))
    parser.add_argument('--eval-weights-dir', type=Path, default=Path(os.environ.get('KAIROS_EVAL_WEIGHTS_DIR', REPO / 'tools/closed_loop_benchmarks/checkpoints/Generalist')))
    parser.add_argument('--generalist-hub-file', default=os.environ.get('KAIROS_GENERALIST_FILE'))
    parser.add_argument('--generalist-repo', default=os.environ.get('KAIROS_GENERALIST_REPO'))
    parser.add_argument('--plan', action='store_true', help='Show resources and identities without network or writes')
    parser.add_argument('--verify-only', action='store_true', help='Offline full SHA check; no downloads, links or env-file changes')
    parser.add_argument('--anonymous', action='store_true', help='Do not use any HF account token')
    args = parser.parse_args(argv)
    lock = json.loads(args.manifest.read_text()); validate_lock(lock)
    if args.generalist_repo:
        if args.generalist_repo != lock['resources']['generalist']['repo_id']:
            lock['resources']['generalist']['revision'] = None
        lock['resources']['generalist']['repo_id'] = args.generalist_repo
    if args.generalist_hub_file:
        lock['resources']['generalist']['files'][0]['path'] = args.generalist_hub_file
        validate_lock(lock)
    root = args.root.expanduser().absolute()
    if args.plan:
        print(json.dumps({'model': args.model, 'root': str(root), 'resources': {k: lock['resources'][k] for k in lock['profiles'][args.model]}}, indent=2)); return
    overrides = {k: v.expanduser().absolute() for k, v in {
        'base': args.base_file, 'generalist': args.generalist_file, 'text_encoder': args.text_encoder_dir, 'vae': args.vae_file}.items() if v is not None}
    eval_checkpoint = args.eval_weights_dir.expanduser().absolute() / 'model.safetensors'
    reused_installation = False
    if (args.model == 'generalist' and 'generalist' not in overrides
            and eval_checkpoint.is_file() and not eval_checkpoint.is_symlink()):
        # An installed runtime checkpoint is itself an accepted release identity; reuse it
        # offline instead of requiring the Hub export again (as the former get_models.sh did).
        overrides['generalist'] = eval_checkpoint
        reused_installation = True
        print(f'Reusing installed Generalist checkpoint: {eval_checkpoint}', file=sys.stderr, flush=True)
    try:
        if args.model == 'generalist' and overrides.get('generalist'):
            try:
                generalist_local_identity(lock, overrides['generalist'])
            except ValueError as exc:
                if reused_installation:
                    raise ValueError(f'{exc}: installed {eval_checkpoint} is not the locked release; '
                                     'it is never overwritten, move it aside to reinstall') from exc
                raise
        with (nullcontext() if args.verify_only else download_lock(root)):
            verifier = Verifier()
            paths, receipt = prepare_resources(lock, args.model, root, overrides, Hub(args.anonymous), args.verify_only,
                                               link_generalist=False, verifier=verifier)
            if not args.verify_only:
                if args.model == 'generalist':
                    paths['generalist'] = install_generalist(paths['generalist'], eval_checkpoint,
                                                             verifier.identities[str(paths['generalist'])])
                    receipt['installed_checkpoint'] = str(paths['generalist'])
                    receipt['reused_installed_checkpoint'] = reused_installation
                env_text = environment_text(args.model, paths)
                atomic_write(root / (args.model + '.env'), env_text)
                # Existing simulator examples consume this path. Base never changes it.
                if args.model == 'generalist':
                    atomic_write(REPO / 'tools/closed_loop_benchmarks/env/models.env', env_text)
                atomic_write(root / (args.model + '.receipt.json'), json.dumps(receipt, indent=2) + '\n')
        print(json.dumps({'verified': True, 'model': args.model, 'paths': {k: str(v) for k, v in paths.items()},
                          'env_file': None if args.verify_only else str(root / (args.model + '.env'))}, indent=2))
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f'ERROR: {exc}\n')


if __name__ == '__main__':
    main()
