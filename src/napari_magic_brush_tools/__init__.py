try:
    from ._version import version as __version__
except ImportError:
    __version__ = 'unknown'

from napari_magic_brush_tools.magic_brush_tools import (
    get_tools,
    install,
    uninstall,
)

__all__ = ('get_tools', 'install', 'uninstall')
