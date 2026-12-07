# SPDX-License-Identifier: Apache-2.0
"""Run one composed RoboCasa50 observation with the Thor release image."""

import argparse
import json
import os
import sys
from pathlib import Path

from _startup import load_policy

import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "stats", "text-encoder", "vae", "image", "request"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("/cache"))
    args = parser.parse_args()
    request = json.loads(args.request.read_text(encoding="utf-8"))
    with Image.open(args.image) as source:
        image = np.array(source.convert("RGB"))
    # Native tuning logs also use fd 1. Keep the original stdout for the result.
    with os.fdopen(os.dup(1), "w", encoding="utf-8") as response:
        os.dup2(2, 1)
        model = load_policy(args.checkpoint, args.stats, args.text_encoder, args.vae, args.cache)
        from policy import format_prompt

        print("Running the first prediction, including kernel warm-up and CUDA Graph capture.",
              file=sys.stderr, flush=True)
        action = model.predict(image, request["state_uas"], format_prompt(request["prompt"]),
                               seed=request.get("seed", 0))
        print("Model ready. First prediction complete.", file=sys.stderr, flush=True)
        json.dump({"action_uas": action.tolist()}, response, allow_nan=False)
        response.write("\n")


if __name__ == "__main__":
    main()
