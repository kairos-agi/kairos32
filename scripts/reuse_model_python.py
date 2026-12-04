"""Forward to the original interpreter without resolving away its virtual environment."""
import argparse
import os
from pathlib import Path
import shlex
import shutil


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('interpreter')
    p.add_argument('destination', type=Path)
    a = p.parse_args()
    original = shutil.which(a.interpreter)
    if not original:
        p.error(f'interpreter is not executable: {a.interpreter}')
    original = os.path.abspath(original)  # Do not use realpath/readlink -f on a venv's python.
    if original == str(a.destination.absolute()):
        p.error('source and destination interpreters must differ')
    if a.destination.exists() or a.destination.is_symlink():
        p.error(f'refusing to replace {a.destination}')
    a.destination.parent.mkdir(parents=True, exist_ok=True)
    a.destination.write_text('#!/bin/sh\nexec ' + shlex.quote(original) + ' "$@"\n')
    a.destination.chmod(0o755)


if __name__ == '__main__':
    main()
