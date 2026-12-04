"""Download through the public Hub API in the model environment (Hub >= 1.0)."""
import argparse
from huggingface_hub import hf_hub_download, snapshot_download


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('repo')
    p.add_argument('file', help='empty string downloads the repository snapshot')
    p.add_argument('destination')
    p.add_argument('--repo-type', choices=['model', 'dataset', 'space'], default='model')
    a = p.parse_args()
    options = dict(repo_id=a.repo, local_dir=a.destination, repo_type=a.repo_type)
    if a.file:
        hf_hub_download(filename=a.file, **options)
    else:
        snapshot_download(**options)


if __name__ == '__main__':
    main()
