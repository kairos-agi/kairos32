"""Check the configured reference Qwen / VAE files without loading tensors."""
import argparse
import hashlib
import json
import os
from pathlib import Path


def check(path, expected, full):
    if not path.is_file() or path.stat().st_size != expected['bytes']:
        raise ValueError(f'Missing or incorrectly sized model asset: {path}')
    if full or expected['bytes'] < 64*1024*1024:
        digest=hashlib.sha256()
        with path.open('rb') as f:
            for buf in iter(lambda:f.read(8*1024*1024),b''): digest.update(buf)
        if digest.hexdigest()!=expected['sha256']: raise ValueError(f'Model asset SHA-256 differs: {path}')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--full',action='store_true',help='also hash large weight files (recommended once per immutable deployment)');a=p.parse_args()
    ref=json.loads((Path(__file__).resolve().parents[1]/'tools/closed_loop_benchmarks/checkpoints/Generalist/auxiliary_assets.json').read_text())
    try:
        for name,rec in ref['text_encoder'].items(): check(Path(os.environ['KAIROS_TEXT_ENCODER'])/name,rec,a.full)
        check(Path(os.environ['KAIROS_VAE']),ref['vae'],a.full)
    except (KeyError,ValueError,OSError) as error:p.exit(1,f'Evaluation assets: {error}\n')
    print('Qwen and VAE match reference '+('SHA-256.' if a.full else 'sizes; config and tokenizer hashes verified.'))
