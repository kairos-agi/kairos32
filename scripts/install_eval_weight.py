"""Verify the official Hub checkpoint and optionally link it."""
import argparse
import hashlib
import json
from pathlib import Path

BUNDLE = Path(__file__).resolve().parents[1] / 'tools/closed_loop_benchmarks/checkpoints/Generalist'


def verify(source, reference):
    if source.stat().st_size != reference['checkpoint_bytes']:
        raise ValueError('Expected the unmodified Generalist Hub checkpoint')
    digest = hashlib.sha256()
    with source.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            digest.update(chunk)
    if digest.hexdigest() != reference['sha256']:
        raise ValueError('Generalist Hub SHA-256 mismatch')


def install(source, destination, reference):
    source = source.resolve(strict=True)
    verify(source, reference)
    if destination.name != reference['checkpoint']:
        raise ValueError('Unexpected destination filename')
    if destination.exists() and destination.samefile(source):
        return
    if destination.exists() or destination.is_symlink():
        raise ValueError(f'{destination} already exists. Choose a fresh --eval-weights-dir or use KAIROS_CHECKPOINT directly.')
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.symlink_to(source)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path, nargs='?')
    args = parser.parse_args()
    reference = json.loads((BUNDLE / 'reference.json').read_text())
    try:
        if args.destination is None:
            verify(args.source, reference)
        else:
            install(args.source, args.destination, reference)
    except (OSError, ValueError) as exc:
        parser.exit(1, f'Generalist weight: {exc}\n')
