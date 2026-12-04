"""Verify or install the pinned Generalist weights. Never modify the input file."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import tempfile

BUNDLE=Path(__file__).resolve().parents[1]/'tools/closed_loop_benchmarks/checkpoints/Generalist'


def transfer(source, output, ref):
    size=source.stat().st_size
    choices=[(ref,'native'),(ref['portable'],'portable'),(ref['hub'],'hub')]
    artifact,kind=next(((v,k) for v,k in choices if v['checkpoint_bytes']==size),(None,None))
    if artifact is None: raise ValueError(f'Unrecognized Generalist checkpoint size: {size}')
    if kind=='hub' and output is None: raise ValueError('Install the release export with scripts/get_models.sh before launching')
    src_sha=hashlib.sha256(); dst_sha=hashlib.sha256()
    with source.open('rb') as inp:
        prefix=inp.read(8); length=struct.unpack('<Q',prefix)[0]
        if not 0<length<=min(size-8,64<<20): raise ValueError('Invalid safetensors header length')
        raw=inp.read(length); header=prefix+raw; src_sha.update(header)
        if kind=='hub':
            tensors=json.loads(raw); tensors['__metadata__']=ref['metadata']; encoded=json.dumps(tensors,sort_keys=True,separators=(',',':')).encode(); encoded+=b' '*(-len(encoded)%8); header=struct.pack('<Q',len(encoded))+encoded
        if output: output.write(header); dst_sha.update(header)
        for chunk in iter(lambda:inp.read(8<<20),b''):
            src_sha.update(chunk)
            if output:
                output.write(chunk)
                if kind=='hub': dst_sha.update(chunk)
    if src_sha.hexdigest()!=artifact['sha256']: raise ValueError(f'{kind} checkpoint SHA-256 differs')
    if kind=='hub' and dst_sha.hexdigest()!=ref['portable']['sha256']: raise ValueError('Reconstructed checkpoint SHA-256 differs')
    return kind


def install(source,dest,ref,source_verified=False):
    if dest.name!=ref['checkpoint']: raise ValueError('Unexpected destination filename')
    if dest.exists() and not dest.is_symlink():
        # source_verified: the caller already checked this source's full SHA-256 against reference.json.
        if source_verified and source.samefile(dest): return
        transfer(dest,None,ref)
        if source.samefile(dest) or source_verified: return
        # Validate an explicitly supplied second artifact; all accepted formats have identical tensors.
        if source.stat().st_size==ref['hub']['checkpoint_bytes']:
            digest=hashlib.sha256()
            with source.open('rb') as f:
                for chunk in iter(lambda:f.read(8<<20),b''): digest.update(chunk)
            if digest.hexdigest()!=ref['hub']['sha256']: raise ValueError('Hub checkpoint SHA-256 differs')
        else: transfer(source,None,ref)
        return
    with tempfile.NamedTemporaryFile(dir=dest.parent,prefix='.install-',delete=False) as tmp:
        path=Path(tmp.name)
        try:
            transfer(source,tmp,ref);tmp.close();path.replace(dest)
        finally: path.unlink(missing_ok=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('source',type=Path);parser.add_argument('destination',type=Path,nargs='?');parser.add_argument('--source-verified',action='store_true',help='internal: the caller already verified the source full SHA-256 against reference.json');args=parser.parse_args();ref=json.loads((BUNDLE/'reference.json').read_text())
    try:
        if args.destination: install(args.source,args.destination,ref,args.source_verified)
        else: transfer(args.source,None,ref)
    except (ValueError,OSError,struct.error) as e: parser.exit(1,f'Generalist weight: {e}\n')
