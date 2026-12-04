# SPDX-License-Identifier: Apache-2.0
"""Predict action chunks for one recorded RoboCasa50 episode."""
import argparse
import sys
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--text-encoder", type=Path, required=True)
    parser.add_argument("--vae", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    example = Path(__file__).resolve().parent
    print("Loading the model and preparing KRT caches. A cold start can take several minutes.",
          file=sys.stderr, flush=True)
    from policy import ThorPolicy, format_prompt

    model = ThorPolicy(args.checkpoint, args.checkpoint.with_name("rc50_actiongoal.json"),
                       args.text_encoder, args.vae, Path("/cache"))
    with np.load(example / "close_microwave.npz", allow_pickle=False) as episode:
        prompt = format_prompt(str(episode["prompt"]))
        frames, images, states = episode["frame"], episode["rgb"], episode["state_uas"]
        # The terminal observation records task completion. Only earlier observations request actions.
        print("Running the first prediction, including kernel warm-up and CUDA Graph capture.",
              file=sys.stderr, flush=True)
        actions = []
        for i, (rgb, state) in enumerate(zip(images[:-1], states[:-1], strict=True)):
            actions.append(model.predict(rgb, state, prompt, seed=195 + i))
            if i == 0:
                print("First prediction complete. Continuing the replay.", file=sys.stderr, flush=True)
        np.savez_compressed(args.output, frame=frames[:-1], action_uas=np.stack(actions))
    print(f"Saved {len(actions)} action chunks to {args.output}")


if __name__ == "__main__":
    main()
