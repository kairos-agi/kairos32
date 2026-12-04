import os,json,subprocess,ctypes,ctypes.util
from pathlib import Path
from types import SimpleNamespace
from evaluation.egl_devices import preflight
root=Path.cwd()
for name in ['EGL','GL','GLESv2']:
    lib=ctypes.util.find_library(name)
    print('LIBRARY',name,lib,flush=True)
p=os.environ.get('__EGL_VENDOR_LIBRARY_FILENAMES')
if p:
    vendor=json.loads(Path(p).read_text())['ICD']['library_path']
    print('NVIDIA_VENDOR',vendor,flush=True)
    r=subprocess.run(['ldd',vendor],capture_output=True,text=True,timeout=15)
    print(r.stdout,r.stderr,flush=True)
preflight(SimpleNamespace(gpus=[os.environ.get('KAIROS_DIAG_GPU','0')],egl_devices=None),root)
print('RENDER_DIAGNOSTIC_PASS',flush=True)
