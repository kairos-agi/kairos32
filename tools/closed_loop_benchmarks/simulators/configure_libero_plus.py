"""Install the official Plus asset archive and write its isolated configuration."""
import os
from pathlib import Path, PurePosixPath
import shutil
import zipfile

import yaml


def main():
    root = Path(os.environ['KAIROS_BENCHMARK_ENV_ROOT'])
    source = root / 'sources/LIBERO-plus/libero/libero'
    archive = root / 'cache/libero-plus-assets.zip'
    marker = source / 'assets/.kairos-extracted'
    if not marker.exists():
        with zipfile.ZipFile(archive) as z:
            entries = z.infolist()
            # The release archive contains the author's absolute directory prefix.
            # Keep only the subtree rooted at assets, never that original prefix.
            for index, entry in enumerate(entries):
                parts = PurePosixPath(entry.filename).parts
                if 'assets' not in parts:
                    raise ValueError(f'Unexpected archive member: {entry.filename}')
                relative = PurePosixPath(*parts[parts.index('assets'):])
                if '..' in relative.parts or relative.is_absolute():
                    raise ValueError(f'Unsafe archive member: {entry.filename}')
                target = source / relative
                if entry.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(entry) as src, target.open('wb') as dst:
                        shutil.copyfileobj(src, dst)
                if index % 10000 == 0:
                    print(f'Extracted {index}/{len(entries)}', flush=True)
        marker.write_text(f'{archive.name} bytes={archive.stat().st_size}\n')
    config = root / 'config/libero_plus'
    config.mkdir(parents=True, exist_ok=True)
    paths = dict(benchmark_root=str(source), bddl_files=str(source/'bddl_files'),
                 init_states=str(source/'init_files'), assets=str(source/'assets'),
                 datasets=str(root/'datasets/libero_plus'))
    (config/'config.yaml').write_text(yaml.safe_dump(paths))
    print('LIBERO_PLUS_CONFIGURED', flush=True)


if __name__ == '__main__':
    main()
