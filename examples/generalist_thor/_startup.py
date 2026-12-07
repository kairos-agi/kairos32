# SPDX-License-Identifier: Apache-2.0
"""Console startup for the stand-alone inference commands."""

import ctypes
import os
import shutil
import sys
import tempfile
from contextlib import ExitStack


def load_policy(checkpoint, stats, text_encoder, vae, cache):
    print("Loading the model and preparing KRT caches. A cold start can take several minutes.",
          file=sys.stderr, flush=True)
    # Exporters also write directly to native stdout/stderr. Keep their diagnostics
    # for failed loads without interleaving them with progress or the JSON response.
    sys.stdout.flush()
    with tempfile.TemporaryFile() as log, os.fdopen(os.dup(1), "wb") as out, os.fdopen(os.dup(2), "wb") as err:
        try:
            with ExitStack() as restore:
                for fd, original in ((1, out), (2, err)):
                    restore.callback(os.dup2, original.fileno(), fd)
                    os.dup2(log.fileno(), fd)
                restore.callback(ctypes.CDLL(None).fflush, None)
                restore.callback(sys.stderr.flush)
                restore.callback(sys.stdout.flush)
                from policy import ThorPolicy

                return ThorPolicy(checkpoint, stats, text_encoder, vae, cache)
        except Exception:
            log.seek(0)
            shutil.copyfileobj(log, err)
            raise
