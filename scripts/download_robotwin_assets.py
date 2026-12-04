"""Download and unpack the three pinned RoboTwin asset groups with the model Hub client."""
import argparse
from pathlib import Path
from huggingface_hub import hf_hub_download
from asset_files import extract_cached_zip


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('destination', type=Path)
    p.add_argument('cache', type=Path)
    a = p.parse_args()
    a.cache.mkdir(parents=True, exist_ok=True)
    for filename in ['background_texture.zip', 'embodiments.zip', 'objects.zip']:
        archive = a.cache / filename
        extract_cached_zip(archive, a.destination,
            lambda: hf_hub_download(repo_id='TianxingChen/RoboTwin2.0', filename=filename,
                                   repo_type='dataset', local_dir=str(a.cache)))


if __name__ == '__main__':
    main()
