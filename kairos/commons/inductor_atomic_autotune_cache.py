"""Atomic writes for torch inductor's local autotune cache.

torch 2.6 `_LocalAutotuneCacheBackend._put` does `open(key, "wb").write(data)`. When several nodes share one
TORCHINDUCTOR_CACHE_DIR on a shared file system, two concurrent writes of the
same `.best_config` can leave a file holding the tail of the longer write after the shorter one; the next read then
raises JSONDecodeError ("Extra data") and kills the rank. Write to a unique temp file and
rename over the key instead; readers see either the old or the new complete file. The cached content is unchanged."""
import os
import uuid


def install():
    from torch._inductor.runtime import autotune_cache as ac
    backend = ac._LocalAutotuneCacheBackend
    if getattr(backend, '_kairos_atomic_put', False):
        return

    def _put(self, key, data):
        os.makedirs(os.path.dirname(key), exist_ok=True)
        tmp = f'{key}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}'
        with open(tmp, 'wb') as fd:
            fd.write(data)
        os.replace(tmp, key)

    backend._put = _put
    backend._kairos_atomic_put = True
