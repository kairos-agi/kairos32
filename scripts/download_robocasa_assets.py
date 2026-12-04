"""Download every pinned RoboCasa50 asset group, including aigen_objs, without stdin prompts."""
import argparse
import importlib.util
from pathlib import Path
import subprocess
import zipfile
from asset_files import extract_cached_zip


def download_archive(url, archive):
    partial = archive.with_suffix('.zip.part')
    # A prior process may have finished downloading but stopped before the atomic rename.
    if partial.is_file() and zipfile.is_zipfile(partial):
        partial.replace(archive)
        return
    resume = partial.is_file() and partial.stat().st_size > 0
    command = ['curl', '-fL', '--retry', '3', '--write-out', '%{http_code}', '-o', str(partial)]
    result = subprocess.run(command + (['-C', '-'] if resume else []) + [url],
                            text=True, stdout=subprocess.PIPE)
    # Some mirrors ignore Range or reject the saved offset. Start fresh in these cases only;
    # authentication, missing files and other failures must still propagate.
    if resume and (result.returncode == 33 or
                   (result.returncode == 22 and result.stdout.strip() == '416')):
        print(f'Resume unsupported; restarting download: {archive.name}', flush=True)
        result = subprocess.run(command + [url], text=True, stdout=subprocess.PIPE)
    result.check_returncode()
    partial.replace(archive)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('cache', type=Path)
    a = p.parse_args()
    spec = importlib.util.spec_from_file_location('pinned_robocasa_download',
        a.source / 'robocasa/scripts/download_kitchen_assets.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    a.cache.mkdir(parents=True, exist_ok=True)
    # Use the pinned upstream registry, including the group skipped by its interactive main().
    for name, config in module.DOWNLOAD_ASSET_REGISTRY.items():
        archive = a.cache / (name + '.zip')
        print(f'Installing RoboCasa50 {name}', flush=True)
        extract_cached_zip(archive, Path(config['folder']).parent,
                           lambda: download_archive(config['url'], archive))


if __name__ == '__main__':
    main()
