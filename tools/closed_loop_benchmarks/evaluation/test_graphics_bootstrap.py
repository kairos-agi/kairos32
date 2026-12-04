import json
import pytest
from evaluation.graphics_bootstrap import configure

def test_register_exact_driver_and_remove_software_overrides(tmp_path):
    driver=tmp_path/'driver'/'libEGL_nvidia.so.1';driver.parent.mkdir();driver.touch()
    env={'LD_LIBRARY_PATH':'/existing','LIBGL_ALWAYS_SOFTWARE':'1','MESA_LOADER_DRIVER_OVERRIDE':'llvmpipe'}
    changes,removed=configure(tmp_path/'cache',str(driver),env)
    assert json.loads(open(changes['__EGL_VENDOR_LIBRARY_FILENAMES']).read())['ICD']['library_path']==str(driver)
    assert changes['LD_LIBRARY_PATH'].split(':')[-2:]==['/existing',str(driver.parent)]
    assert set(removed)=={'LIBGL_ALWAYS_SOFTWARE','MESA_LOADER_DRIVER_OVERRIDE'}
    assert changes['MUJOCO_GL']=='egl'

def test_missing_driver_fails_without_software_fallback(tmp_path):
    with pytest.raises(RuntimeError,match='graphics driver mounts'):configure(tmp_path,None,{})

def test_bundled_dispatch_precedes_host_libraries(tmp_path,monkeypatch):
    import evaluation.graphics_bootstrap as module
    monkeypatch.setattr(module,'__file__',str(tmp_path/'evaluation/graphics_bootstrap.py'))
    bundle=tmp_path/'env/tools/glvnd/usr/lib/x86_64-linux-gnu'
    bundle.mkdir(parents=True);(bundle/'libEGL.so.1').touch()
    changes,_=configure(tmp_path/'cache','/driver/libEGL_nvidia.so.1',{'LD_LIBRARY_PATH':'/host'})
    assert changes['LD_LIBRARY_PATH']==str(bundle)+':/host:/driver'
