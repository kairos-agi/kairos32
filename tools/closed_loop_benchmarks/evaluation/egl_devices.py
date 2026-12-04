"""Resolve EGL ordinals independently of CUDA visibility before model loading."""
import ctypes
import ctypes.util
import os


def device_count():
    from OpenGL import platform
    egl = platform.PLATFORM.EGL
    egl.eglGetProcAddress.argtypes = [ctypes.c_char_p]
    egl.eglGetProcAddress.restype = ctypes.c_void_p
    address = egl.eglGetProcAddress(b'eglQueryDevicesEXT')
    if not address:
        raise RuntimeError('EGL device enumeration unavailable')
    query = ctypes.CFUNCTYPE(ctypes.c_uint, ctypes.c_int,
                             ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int))(address)
    devices = (ctypes.c_void_p * 256)()
    count = ctypes.c_int()
    if not query(256, devices, ctypes.byref(count)) or count.value < 1:
        raise RuntimeError('No EGL devices exposed; check container graphics driver mounts')
    return count.value


def select(gpu, count, override=None):
    # EGL may expose one device inside a pool container, regardless of CUDA ordinal.
    if override is not None:
        selected = int(override)
    elif count == 1:
        selected = 0
    elif str(gpu).isdigit():
        selected = int(gpu)
    else:
        raise ValueError('Set --egl-devices for UUID or nonnumeric GPU selectors')
    if not 0 <= selected < count:
        raise ValueError(f'EGL index {selected} outside 0..{count-1}; set --egl-devices')
    return str(selected)


def preflight(args, root):
    import json
    import subprocess
    overrides=args.egl_devices.split(',') if args.egl_devices else [None]*len(args.gpus)
    if len(overrides)!=len(args.gpus):
        raise ValueError('--egl-devices must align with --gpus')
    mapping={}
    # Check only the simulator environments of the requested benchmarks (all of them by default).
    benchmarks=set(getattr(args,'benchmarks',None) or ('libero','libero_plus','robocasa50','robotwin'))
    prefixes=[p for p,needed in (('libero',{'libero','libero_plus'}),
                                 ('robocasa50',{'robocasa50'})) if benchmarks & needed]
    import time
    receipt=root/'env/cache'/f'render-preflight-{time.time_ns()}.jsonl'
    receipt.parent.mkdir(parents=True,exist_ok=True)
    receipt.touch()
    print('Render receipt: '+str(receipt),flush=True)
    def record(event):
        with receipt.open('a') as f: f.write(json.dumps(event)+'\n')
    for gpu,override in zip(args.gpus,overrides):
        env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=gpu,PYOPENGL_PLATFORM='egl')
        command=[str(root/'env/prefixes/libero/bin/python'),'-c',
            'from evaluation.egl_devices import device_count; print(device_count())']
        try:
            probe=subprocess.run(command,cwd=root,env=env,capture_output=True,text=True,timeout=30)
        except (subprocess.TimeoutExpired, OSError) as exc:
            record(dict(event='egl_enumeration_failed',gpu=gpu,error=str(exc)))
            raise RuntimeError(f'EGL enumeration could not finish for GPU {gpu}. Receipt: {receipt}: {exc}') from exc
        record(dict(event='egl_enumeration',gpu=gpu,returncode=probe.returncode,
                    stdout=probe.stdout,stderr=probe.stderr,
                    vendor=env.get('__EGL_VENDOR_LIBRARY_FILENAMES'),
                    library_path=env.get('LD_LIBRARY_PATH')))
        if probe.returncode:
            raise RuntimeError(f'EGL enumeration failed for GPU {gpu}. Receipt: {receipt}\n'
                               f'{probe.stdout}\n{probe.stderr}')
        count=int(probe.stdout.strip());mapping[gpu]=select(gpu,count,override)
        print(json.dumps(dict(event='egl_mapping',gpu=gpu,egl_count=count,egl_device=mapping[gpu])),flush=True)
        env.update(MUJOCO_EGL_DEVICE_ID=mapping[gpu],MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl')
        for prefix in prefixes:
            code='''import mujoco
m=mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom type="sphere" size=".1"/></worldbody></mujoco>')
d=mujoco.MjData(m)
r=mujoco.Renderer(m,64,64)
r.update_scene(d)
assert r.render().shape==(64,64,3)
from OpenGL import GL
renderer=GL.glGetString(GL.GL_RENDERER).decode()
print(renderer)
assert not any(x in renderer.lower() for x in ('llvmpipe','softpipe','software')), renderer
if hasattr(r,'close'): r.close()
else:
    r._mjr_context.free()
    r._gl_context.free()
'''
            result=subprocess.run([str(root/f'env/prefixes/{prefix}/bin/python'),'-c',code],cwd=root,env=env,timeout=60,capture_output=True,text=True)
            record(dict(gpu=gpu,egl_device=mapping[gpu],environment=prefix,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr))
            if result.returncode:
                raise RuntimeError(f"GPU {gpu} / {prefix} rendering failed. NVIDIA EGL bootstrap was applied; check driver/device mounts. Receipt: {receipt}\n{result.stdout}\n{result.stderr}")
        twin_code="""import sapien.core as s
import numpy as np
e=s.Engine();renderer=s.SapienRenderer();e.set_renderer(renderer)
scene=e.create_scene();scene.set_ambient_light([1,1,1])
camera=scene.add_camera('preflight',64,64,1.0,0.1,10)
scene.update_render();camera.take_picture()
a=camera.get_float_texture('Color') if hasattr(camera,'get_float_texture') else camera.get_picture('Color')
assert a.shape==(64,64,4) and np.isfinite(a).all()
print('SAPIEN camera render OK')
"""
        if 'robotwin' in benchmarks:
            result=subprocess.run([str(root/'env/prefixes/robotwin/bin/python'),'-c',twin_code],cwd=root,env=env,timeout=60,capture_output=True,text=True)
            record(dict(gpu=gpu,environment='robotwin',returncode=result.returncode,stdout=result.stdout,stderr=result.stderr))
            result.check_returncode()
        print(json.dumps(dict(event='render_check_ok',gpu=gpu)),flush=True)
    return mapping


if __name__ == '__main__':
    import runpy
    import sys
    gpu = os.environ.get('CUDA_VISIBLE_DEVICES', '0')
    os.environ['MUJOCO_EGL_DEVICE_ID'] = select(
        gpu, device_count(), os.environ.get('MUJOCO_EGL_DEVICE_ID'))
    module = sys.argv.pop(1)
    runpy.run_module(module, run_name='__main__', alter_sys=True)
