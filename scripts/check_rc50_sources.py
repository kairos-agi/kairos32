"""Check the exact RLDX kitchen sources, including its patched RoboCasa submodule."""
import hashlib
import json
from pathlib import Path
import sys


def check(root, assets=False):
    path=Path(__file__).resolve().parents[1]/'tools/closed_loop_benchmarks/generalist/rc50/experiment.json'
    issues=[]
    for rel,digest in json.loads(path.read_text())['source_sha256'].items():
        source=root/rel
        if not source.is_file(): issues.append(f'missing: {source}')
        elif hashlib.sha256(source.read_bytes()).hexdigest()!=digest: issues.append(f'wrong version or patch: {source}')
    if assets:
        base=root/'external_dependencies/robocasa/robocasa/models/assets'
        for rel in ('textures','generative_textures','objects/objaverse'):
            directory=base/rel
            if not directory.is_dir() or not any(directory.iterdir()): issues.append(f'missing kitchen assets: {directory}')
        if next((base/'fixtures').rglob('*.obj'),None) is None: issues.append('missing kitchen fixture meshes')
        if any(base.glob('*.zip')) or any((base/'objects').glob('*.zip')): issues.append('unextracted kitchen asset archive')
    if issues: raise ValueError('\n'.join(issues))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('rldx_root',type=Path);parser.add_argument('--assets',action='store_true');args=parser.parse_args()
    try: check(args.rldx_root,args.assets)
    except (ValueError,OSError) as e: sys.exit(str(e))
    print('All eight pinned RLDX / RoboCasa sources match.')
