"""Register this container's NVIDIA EGL vendor before any GL imports."""
import ctypes.util
import glob
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time


def discover_library():
    candidates=[]
    for executable in ('/sbin/ldconfig','/usr/sbin/ldconfig'):
        try:
            out=subprocess.run([executable,'-p'],capture_output=True,text=True,timeout=10)
            candidates += [line.split('=>',1)[1].strip() for line in out.stdout.splitlines()
                           if 'libEGL_nvidia.so' in line and '=>' in line]
            break
        except (OSError,subprocess.TimeoutExpired):pass
    directories=[p for p in os.environ.get('LD_LIBRARY_PATH','').split(':') if p]
    directories += ['/usr/lib/x86_64-linux-gnu','/usr/lib64','/usr/lib','/usr/local/nvidia/lib64',
                    '/usr/local/nvidia/lib','/usr/local/nvidia/lib64/nvidia','/usr/lib/x86_64-linux-gnu/nvidia/current']
    for directory in directories:candidates.extend(sorted(glob.glob(directory+'/libEGL_nvidia.so*')))
    for candidate in candidates:
        if Path(candidate).is_file():return str(Path(candidate).resolve())
    return None


def configure(cache,library,environ):
    if not library:
        raise RuntimeError('NVIDIA EGL library libEGL_nvidia.so not found in this container. CUDA visibility alone is insufficient; enable graphics driver mounts in the pool container runtime.')
    cache=cache.resolve()
    cache.mkdir(parents=True,exist_ok=True)
    vendor=cache/f'nvidia-egl-{os.getpid()}-{time.time_ns()}.json'
    vendor.write_text(json.dumps({'file_format_version':'1.0.0','ICD':{'library_path':library}}))
    changes={'__EGL_VENDOR_LIBRARY_FILENAMES':str(vendor),'MUJOCO_GL':'egl','PYOPENGL_PLATFORM':'egl',
             '__GLX_VENDOR_LIBRARY_NAME':'nvidia'}
    # Ship only vendor-neutral GLVND dispatch libraries. The NVIDIA vendor
    # must still come from this container's matching driver mount.
    directory=str(Path(library).parent)
    bundled=Path(__file__).resolve().parents[1]/'env/tools/glvnd/usr/lib/x86_64-linux-gnu'
    dispatch=str(bundled) if (bundled/'libEGL.so.1').is_file() else ''
    changes['LD_LIBRARY_PATH']=':'.join(filter(None,[dispatch,environ.get('LD_LIBRARY_PATH',''),directory]))
    removed=[k for k in ('LIBGL_ALWAYS_SOFTWARE','MESA_LOADER_DRIVER_OVERRIDE','GALLIUM_DRIVER') if k in environ]
    return changes,removed


def main():
    cache=Path(sys.argv[1]);library=discover_library()
    receipt={'library':library,'previous':{k:os.environ.get(k) for k in ('NVIDIA_DRIVER_CAPABILITIES','__EGL_VENDOR_LIBRARY_FILENAMES','LIBGL_ALWAYS_SOFTWARE','MESA_LOADER_DRIVER_OVERRIDE','GALLIUM_DRIVER')}}
    try:
        changes,removed=configure(cache,library,os.environ)
        receipt.update(environment=changes,removed=removed,status='configured')
    except RuntimeError as e:
        receipt.update(status='failed',error=str(e));cache.mkdir(parents=True,exist_ok=True)
        (cache/f'graphics-bootstrap-{os.getpid()}.json').write_text(json.dumps(receipt,indent=2))
        raise SystemExit(str(e))
    path=cache/f'graphics-bootstrap-{os.getpid()}.json';path.write_text(json.dumps(receipt,indent=2))
    print('Graphics bootstrap receipt: '+str(path),file=sys.stderr)
    for k in removed:print('unset '+k)
    for k,v in changes.items():print('export '+k+'='+shlex.quote(v))

if __name__=='__main__':main()
