"""Helpers shared by the launch files (not a launch file itself)."""
import os


def gpu_env(gazebo=True):
    """Environment for GPU rendering on WSL2 (no-op elsewhere or with LIBGL_ALWAYS_SOFTWARE=1).

    gazebo: also apply the memory-leak workaround needed by Gazebo's renderer (Ogre 2); RViz does not need it.
    """
    if not os.path.exists('/dev/dxg') or os.environ.get('LIBGL_ALWAYS_SOFTWARE') == '1':
        return {}
    env = {'GALLIUM_DRIVER': os.environ.get('GALLIUM_DRIVER', 'd3d12')}
    # Mesa may pick a non-working adapter (e.g. the Basic Render Driver) unless told which GPU to use.
    adapter = os.environ.get('MESA_D3D12_DEFAULT_ADAPTER_NAME')
    if adapter is None and os.path.exists('/usr/lib/wsl/lib/libcuda.so.1'):
        adapter = 'NVIDIA'
    if adapter:
        env['MESA_D3D12_DEFAULT_ADAPTER_NAME'] = adapter
    if gazebo and env['GALLIUM_DRIVER'] == 'd3d12':
        # Mesa's d3d12 driver (seen with 25.2.8) leaks memory on every indirect draw call: ~300 KB per frame
        # in this world, i.e. ~20 MB/s for the Gazebo window. Hiding the feature (core since OpenGL 4.3)
        # makes Ogre 2 use direct draws. The images are the same and nothing leaks.
        env['MESA_GL_VERSION_OVERRIDE'] = '4.2'
        env['MESA_EXTENSION_OVERRIDE'] = '-GL_ARB_multi_draw_indirect -GL_ARB_draw_indirect'
    return env
