"""Synthetic real-model request probe; NOT a simulator evaluation or success score."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from evaluation.client import PolicyClient
from evaluation.normalization import TrainingNormalizer
from evaluation.slots import CONTRACTS


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--benchmark', choices=CONTRACTS, default='libero')
    p.add_argument('--url', default='http://127.0.0.1:8008')
    p.add_argument('--output', required=True)
    args = p.parse_args()
    stats = TrainingNormalizer(None, args.benchmark, args.checkpoint).stats['state']
    state = (np.asarray(stats['q1']) + np.asarray(stats['q99'])) / 2
    state[~np.asarray(CONTRACTS[args.benchmark].mask('state'))] = 0
    client = PolicyClient(args.url, timeout=900)
    health = client.health()
    actions, metadata = client.predict(args.benchmark, state, Image.new('RGB',(256,256)),
                                      'Pick up the object.', horizon=8, denoising_steps=2)
    result = dict(scope='synthetic real-model HTTP probe, not closed-loop evaluation',
                  health=health, benchmark=args.benchmark, action_shape=list(actions.shape),
                  finite=bool(np.isfinite(actions).all()), checkpoint=metadata['checkpoint'])
    Path(args.output).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
