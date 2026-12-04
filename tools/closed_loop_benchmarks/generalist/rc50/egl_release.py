"""Release an obsolete RoboSuite renderer in its own EGL context."""

import ctypes


def install():
    from robosuite.renderers.context import egl_context
    from robosuite.utils.binding_utils import MjRenderContext

    egl = egl_context.EGL
    original = MjRenderContext.__del__
    if getattr(original, "_rc50_egl_release", False):
        return

    def release(renderer):
        gl = getattr(renderer, "gl_ctx", None)
        handle = getattr(gl, "_context", None)
        if not isinstance(gl, egl_context.EGLGLContext) or not handle:
            return original(renderer)

        previous = egl.eglGetCurrentContext()
        restore = bool(previous) and (
            ctypes.cast(previous, ctypes.c_void_p).value
            != ctypes.cast(handle, ctypes.c_void_p).value
        )
        gl.make_current()
        try:
            original(renderer)
        finally:
            if restore and not egl.eglMakeCurrent(
                egl_context.EGL_DISPLAY, egl.EGL_NO_SURFACE, egl.EGL_NO_SURFACE, previous
            ):
                raise RuntimeError("Failed to restore the active RoboCasa EGL context")

    release._rc50_egl_release = True
    MjRenderContext.__del__ = release
