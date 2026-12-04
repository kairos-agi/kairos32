"""Extract assets and verify static files plus locally rendered RoboTwin configuration."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import stat
import zipfile
import zlib


def extract_zip(archive, destination):
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        # Validate every member before writing any data, including existing destination symlinks.
        for entry in z.infolist():
            name = PurePosixPath(entry.filename)
            target = (destination / str(name)).resolve()
            if (name.is_absolute() or '..' in name.parts or
                    stat.S_ISLNK(entry.external_attr >> 16) or not target.is_relative_to(destination)):
                raise ValueError(f'Unsafe archive member: {entry.filename}')
        z.extractall(destination)


def extract_cached_zip(archive, destination, download):
    """Retry a corrupt cached/downloaded ZIP once; keep other extraction failures visible."""
    archive = Path(archive)
    for attempt in range(2):
        if not archive.is_file():
            download()
        try:
            extract_zip(archive, destination)
        except (zipfile.BadZipFile, zlib.error, EOFError):
            # This function is for task-owned download caches, not arbitrary input archives.
            archive.unlink(missing_ok=True)
            if attempt:
                raise
            print(f'Invalid cached ZIP; downloading again: {archive}', flush=True)
        else:
            return


def matches(path, record):
    if not path.is_file() or path.stat().st_size != record['bytes']:
        return False
    return 'sha256' not in record or hashlib.sha256(path.read_bytes()).hexdigest() == record['sha256']


def rendered_template(template, root):
    return template.read_text().replace('${ASSETS_PATH}', str(root.resolve())).replace(
        '$ASSETS_PATH', str(root.resolve())).encode()


def generated_configs(files):
    return {rel[:-8] + '.yml': rel for rel in files
            if rel.startswith('assets/embodiments/') and rel.endswith('_tmp.yml')}


def configure_robotwin(root, files):
    templates = generated_configs(files)
    if not templates:
        raise ValueError('No pinned RoboTwin embodiment templates found')
    # Validate all templates before replacing any configuration.
    for rel in templates.values():
        if not matches(root / rel, files[rel]):
            raise ValueError(f'Missing or changed RoboTwin template: {rel}')
    for target, template in templates.items():
        (root / target).write_bytes(rendered_template(root / template, root))
    print(f'RoboTwin: rendered {len(templates)} local path configurations')


def verify(root, name, files):
    generated = generated_configs(files) if name == 'RoboTwin' else {}
    errors = []
    for rel, record in files.items():
        path = root / rel
        if rel in generated:
            template = generated[rel]
            valid = (matches(root / template, files[template]) and path.is_file() and
                     path.read_bytes() == rendered_template(root / template, root))
        else:
            valid = matches(path, record)
        if not valid:
            errors.append(rel)
    return errors


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='operation', required=True)
    unzip = sub.add_parser('extract')
    unzip.add_argument('archive', type=Path)
    unzip.add_argument('destination', type=Path)
    for operation in ['copy', 'configure-robotwin', 'verify']:
        cmd = sub.add_parser(operation)
        cmd.add_argument('--inventory', type=Path, required=True)
        cmd.add_argument('--root', type=Path, required=True)
        cmd.add_argument('--sources', nargs='+', required=True)
        if operation == 'copy':
            cmd.add_argument('--from-root', type=Path, required=True)
        if operation == 'verify':
            cmd.add_argument('--report', type=Path)
    a = p.parse_args()
    if a.operation == 'extract':
        extract_zip(a.archive, a.destination)
        return
    inventory = json.load(gzip.open(a.inventory, 'rt'))
    results = {}
    for name in a.sources:
        files = inventory[name]['files']
        root = a.root / name
        if a.operation == 'copy':
            generated = generated_configs(files) if name == 'RoboTwin' else {}
            for rel, record in files.items():
                if rel in generated or matches(root / rel, record):
                    continue
                source = a.from_root / name / rel
                if matches(source, record):
                    (root / rel).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, root / rel)
        elif a.operation == 'configure-robotwin':
            if name != 'RoboTwin':
                p.error('configure-robotwin only supports RoboTwin')
            configure_robotwin(root, files)
        else:
            errors = verify(root, name, files)
            results[name] = dict(expected=len(files), verified=len(files)-len(errors), errors=errors)
            print(f'{name}: {len(files)-len(errors)}/{len(files)} assets verified')
    if a.operation == 'verify':
        if a.report:
            a.report.parent.mkdir(parents=True, exist_ok=True)
            a.report.write_text(json.dumps(results, indent=2) + '\n')
        bad = {name: rec['errors'] for name, rec in results.items() if rec['errors']}
        if bad:
            for name, errors in bad.items():
                print(f'{name}: missing/different assets, examples: {errors[:5]}')
            raise SystemExit('Asset verification failed. Restore the listed files from the publisher; '
                             'do not create empty substitutes or disable the inventory check.')


if __name__ == '__main__':
    main()
