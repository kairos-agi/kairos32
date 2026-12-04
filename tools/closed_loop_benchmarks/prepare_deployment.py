"""Verify the frozen evaluator and refresh its portable deployment receipt.

Run after placing the checkout at its final execution path. This does not install
simulators, copy model files, or weaken any model/normalization checks.
"""
import hashlib
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    receipt_path = root / 'deployment-g32.json'
    receipt = json.loads(receipt_path.read_text())
    for relative, expected in receipt['files'].items():
        path = (root / relative).resolve(strict=True)
        if not path.is_relative_to(root):
            raise ValueError('File escapes deployment: ' + relative)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError('Evaluator checksum mismatch: ' + relative)
    if receipt['target_root'] != '.':
        raise ValueError('Expected a portable deployment receipt')
    for line in (root/'SHA256SUMS').read_text().splitlines():
        expected, name = line.split('  ', 1)
        path = (root/name).resolve(strict=True)
        if not path.is_relative_to(root) or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError('Release checksum mismatch: ' + name)
    print('Verified and bound', len(receipt['files']), 'runtime files to', root)


if __name__ == '__main__':
    main()
