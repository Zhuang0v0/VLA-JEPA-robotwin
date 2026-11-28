"""Keep RT evaluation unchanged; label an explicitly selected raster variant."""
import functools
import os
import sys

MODES = ('rt', 'raster_compat')


def validate_mode(mode):
    if mode not in MODES:
        raise ValueError('renderer_mode must be rt or raster_compat')


def initialize_renderer_environment(mode):
    """Call before any SAPIEN import. RT deliberately changes no environment."""
    validate_mode(mode)
    if mode == 'rt':
        return
    if any(value is not None and (name == 'sapien' or name.startswith('sapien.'))
           for name, value in sys.modules.items()):
        raise RuntimeError('Initialize raster_compat before importing SAPIEN')
    os.environ['SAPIEN_DISABLE_RAY_TRACING'] = '1'


def renderer_metadata(mode):
    validate_mode(mode)
    raster = mode == 'raster_compat'
    return dict(renderer_mode=mode, shader='default' if raster else 'rt',
                samples_per_pixel=None if raster else 32,
                path_depth=None if raster else 8, denoiser=None if raster else 'oidn',
                denoiser_used=not raster, ray_tracing_disabled=raster,
                official_rt_protocol=not raster,
                evaluation_variant='non_official_raster_compat' if raster else 'original_rt')


def configure_renderer(mode, render_module=None):
    """After SAPIEN initialization, override only camera shader selection."""
    validate_mode(mode)
    if mode == 'rt':
        return renderer_metadata(mode)
    if os.environ.get('SAPIEN_DISABLE_RAY_TRACING') != '1':
        raise RuntimeError('Raster compatibility environment was not initialized')
    if render_module is None:
        from sapien import render as render_module
    original = render_module.set_camera_shader_dir
    if getattr(original, '_vlajepa_raster_compat', False) is not True:
        @functools.wraps(original)
        def set_raster_camera_shader(shader_dir, *args, **kwargs):
            return original('default', *args, **kwargs)
        set_raster_camera_shader._vlajepa_raster_compat = True
        render_module.set_camera_shader_dir = set_raster_camera_shader
    return renderer_metadata(mode)


def renderer_binding(binding, mode):
    """RT preserves legacy bindings; raster scores cannot share an RT binding."""
    validate_mode(mode)
    if mode == 'rt':
        return binding
    result = dict(binding)
    result['renderer_mode'] = mode
    result['protocol'] = dict(binding['protocol'], renderer_mode=mode)
    return result
