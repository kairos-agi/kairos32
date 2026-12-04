"""Attach installed benchmark programs to a checkout, keeping results and caches local."""
import argparse
import os
from pathlib import Path
import shutil

BENCH = Path(__file__).resolve().parents[1] / 'tools/closed_loop_benchmarks'


def attach(bench, external, benchmark, check=False):
    env = bench/'env'
    external = external.resolve(strict=True)
    if env.is_symlink() or any((env/n).is_symlink() for n in ('results','cache')):
        raise ValueError('env, results and cache must belong to this deployment')
    names = ['prefixes','runtimes','tools']
    required = ['prefixes/kairos/bin/python','runtimes/python310/bin/python3']
    names.extend(n for n in ('sources','config') if benchmark != 'robocasa50' or (external/n).is_dir())
    if benchmark != 'robocasa50':
        required.append('prefixes/libero/bin/python')
    if benchmark in ('robotwin','final'): required.append('prefixes/robotwin/bin/python')
    for n in required:
        if not (external/n).is_file() or not os.access(external/n, os.X_OK):
            raise ValueError(f'Missing executable: {external/n}')
    activation = bench/'simulators/activate.sh'; dest = env/'activate.sh'
    if dest.is_symlink() or (dest.exists() and dest.read_bytes()!=activation.read_bytes()):
        raise ValueError(f'Conflicting activation script: {dest}; use a clean checkout')
    for n in names:
        target = (external/n).resolve(strict=True); local = env/n
        if not target.is_dir() or ((local.exists() or local.is_symlink()) and local.resolve()!=target):
            raise ValueError(f'Conflicting or invalid runtime directory: {local} -> {target}')
    if check: return
    env.mkdir(exist_ok=True)
    for n in names:
        if not (env/n).exists():
            try: (env/n).symlink_to((external/n).resolve(),target_is_directory=True)
            except FileExistsError:
                if (env/n).resolve()!=(external/n).resolve(): raise
    if not dest.exists():
        tmp = env/f'activate.{os.getpid()}.tmp'; shutil.copyfile(activation,tmp); tmp.replace(dest)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('benchmark',choices=('final','libero','libero_plus','robotwin','robocasa50')); p.add_argument('runtime',type=Path);p.add_argument('--check',action='store_true'); a=p.parse_args()
    try: attach(BENCH,a.runtime,a.benchmark,a.check)
    except (OSError,ValueError) as e: p.exit(1,f'Runtime configuration: {e}\n')
