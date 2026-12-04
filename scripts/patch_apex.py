"""Apply the validated Torch 2.6 Python-only Apex compatibility patch.

Pinned upstream: NVIDIA/apex@4db540366dd9e3c1545825550685f630e3efbe01.
Only annotations and Torch 2.6 custom_op selection change; native CUDA libraries do not.
"""
import base64
import csv
import hashlib
import importlib.metadata as metadata
import io

ORIGINAL_SHA256 = '543724a5a1308966f085916ba0801073275da8c1d513eca9e9117e6e7e57e16f'
PATCHED_SHA256 = '35339eb8f5c3966004efeca72bc5a6804666a5837e3faed10fdb96f2a0649b5d'


def patch_source(data):
    digest = hashlib.sha256(data).hexdigest()
    if digest == PATCHED_SHA256:
        return data
    if digest != ORIGINAL_SHA256:
        raise ValueError('Unsupported Apex source: use the pinned commit or a verified compatible wheel; '
                         'refusing to patch unknown code (SHA256=' + digest + ')')
    source = data.decode().replace('list[', 'List[').replace('tuple[', 'Tuple[')
    source = source.replace('    return hasattr(torch.library, "custom_op")',
        '    # Torch 2.6: use Apex native autograd wrappers; custom_op dispatch was unstable.\n'
        '    return hasattr(torch.library, "custom_op") and torch.__version__.split(".")[:2] != ["2", "6"]')
    result = source.encode()
    if hashlib.sha256(result).hexdigest() != PATCHED_SHA256:
        raise ValueError('Apex patch verification failed')
    return result


def main():
    if metadata.version('torch').split('.')[:2] != ['2', '6']:
        raise SystemExit('This installer targets Torch 2.6; use the documented model environment.')
    dist = metadata.distribution('apex')
    relative = 'apex/normalization/fused_layer_norm.py'
    target = dist.locate_file(relative)
    data = patch_source(target.read_bytes())
    record_name = next(p for p in dist.files if str(p).endswith('.dist-info/RECORD'))
    record = dist.locate_file(record_name)
    rows = list(csv.reader(io.StringIO(record.read_text())))
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b'=').decode()
    found = False
    for row in rows:
        if row[0] == relative:
            row[1:] = ['sha256=' + digest, str(len(data))]
            found = True
    if not found:
        raise SystemExit('Apex RECORD does not contain the normalization module')
    target.write_bytes(data)
    output = io.StringIO(newline='')
    csv.writer(output, lineterminator='\n').writerows(rows)
    record.write_text(output.getvalue())
    print('Apex Torch 2.6 compatibility applied: annotations + native autograd dispatch; CUDA binaries unchanged')


if __name__ == '__main__':
    main()
