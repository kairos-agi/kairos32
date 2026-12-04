"""Load the packaged benchmark inventory when disposable cache is absent."""
import json
from pathlib import Path

def load_inventory(root):
    root=Path(root)
    path=root/'env/cache/full-eval-task-inventory.json'
    if not path.is_file():
        path=root/'evaluation/assets/full-eval-task-inventory.json'
    return json.loads(path.read_text())
