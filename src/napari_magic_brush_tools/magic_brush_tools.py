"""
Docked above napari's layer controls for labels layers. Closing it removes the tools.
The label editors (editor.LabelEditor) with the special functionalities are kept here, one per labels layer.
The connection to the ortho view manager is also set up here.
"""

from __future__ import annotations

import weakref
from collections.abc import Callable, Generator
from contextlib import suppress

from napari.layers import Image, Labels
from napari.utils.events import Event
from napari.utils.notifications import show_info
from napari.viewer import Viewer
from qtpy.QtCore import QTimer

from napari_magic_brush_tools.brush import set_special_paint_brush
from napari_magic_brush_tools.controls import MagicPanel
from napari_magic_brush_tools.editor import LabelEditor
from napari_magic_brush_tools.keybindings import (
    EDITOR_CALLBACK,
    KEYS,
    key_bindings,
    set_key_bindings,
)

# keep a reference to the tools of each viewer
_TOOLS: dict[int, MagicBrushTools] = {}

def link_problem(labels: Labels, image: Image) -> str | None:
    """Why an image cannot be linked to a labels layer (None if it can)."""

    if image.multiscale or image.rgb or labels.multiscale:
        return 'The image and the labels must be single scale (and grayscale).'
    if tuple(image.data.shape) != tuple(labels.data.shape):
        return 'The image and the labels must have the same shape.'
    return None


class MagicBrushTools:
    """The magic brush tools of a viewer: the linked labels layers and their
    editors, and their settings (also while not linked)."""

    def __init__(self, viewer: Viewer) -> None:
        self.viewer = viewer
        self.editors: dict[Labels, LabelEditor] = {}
        self._settings = weakref.WeakKeyDictionary()
        self._ortho_syncs = weakref.WeakKeyDictionary()
        viewer.layers.events.removed.connect(self._on_layer_removed)
        self._ortho_manager = self._register_ortho_hook()
        self.panel: MagicPanel | None = None  # dock widget
        self._closed = False

    # linking

    def images_for(self, labels: Labels) -> list[Image]:
        """The available Image layers of the viewer that can be linked (must be non rgb and of same shape)"""

        return [
            layer
            for layer in self.viewer.layers
            if isinstance(layer, Image) and link_problem(labels, layer) is None
        ]

    def settings(self, labels: Labels) -> dict:
        """The settings of a labels layer (kept when it is unlinked)."""

        if labels not in self._settings:
            self._settings[labels] = {
                'tolerance': 0.5,
                'boundary': 'nuclei',
                'smoothness': 0.5,
                'preserve_interfaces': True,
            }
        return self._settings[labels]

    def link(self, labels: Labels, image: Image) -> bool:
        """Link an image to a labels layer to make its paint brush and eraser snap to the
        edges of the image. Returns True if sucessfull."""

        self.unlink(labels)
        if (problem := link_problem(labels, image)) is not None:
            show_info(problem)
            return False
        settings = self.settings(labels)
        editor = LabelEditor(
            self.viewer,
            image.data,
            scale=labels.scale,
        )
        editor.image_layer = image
        editor.tolerance = settings['tolerance']
        editor.boundary = settings['boundary']
        editor.smoothness = settings['smoothness']
        editor.preserve_interfaces = settings['preserve_interfaces']

        def on_setting(name: str, value: float) -> None:
            settings[name] = value
            self._execute_layer_controls_method(labels, 'update_slider')

        editor.on_tolerance_changed = lambda value: on_setting('tolerance', value)
        editor.on_smoothness_changed = lambda value: on_setting(
            'smoothness', value
        )
        editor.on_tool_changed = lambda: self._execute_layer_controls_method(
            labels, 'sync_tool'
        )
        editor.on_keys_changed = self._sync_ortho
        editor.on_split_changed = lambda: self._execute_layer_controls_method(
            labels, 'update_slider'
        )
        self.editors[labels] = editor
        editor.set_target(labels)
        self._execute_layer_controls_method(labels, 'show_tools')
        self._sync_ortho()
        return True

    def unlink(self, labels: Labels) -> None:
        """Unlink the image of a labels layer."""

        editor = self.editors.pop(labels, None)
        if editor is None:
            return
        editor.close()
        self._execute_layer_controls_method(labels, 'show_tools')
        self._sync_ortho()

    def _execute_layer_controls_method(self, labels: Labels, method: str) -> None:
        """Call a method of the panel if it shows a labels layer."""
        panel = self.panel
        if panel is not None and panel.layer is labels:
            with suppress(RuntimeError):  # (deleted)
                getattr(panel, method)()

    def _on_layer_removed(self, event: Event) -> None:
        """Unlink a labels layer when it, its image or its outline is removed."""

        for labels, editor in list(self.editors.items()):
            if event.value in (labels, editor.image_layer, editor.preview_layer):
                self.unlink(labels)

    # clean up

    def close(self) -> None:
        """Remove the tools: unlink the layers and remove the dock widget."""

        if self._closed:
            return
        self._closed = True
        panel, self.panel = self.panel, None
        if _TOOLS.get(id(self.viewer)) is self:
            del _TOOLS[id(self.viewer)]
        if panel is not None:
            panel.disconnect_viewer()
        for labels in list(self.editors):
            self.unlink(labels)
        if panel is not None:
            if panel.dock is not None:  # closed with uninstall
                with suppress(LookupError, RuntimeError, AttributeError):
                    self.viewer.window.remove_dock_widget(panel)
            panel.deleteLater()
        with suppress(TypeError, ValueError):
            self.viewer.layers.events.removed.disconnect(
                self._on_layer_removed
            )
        manager = self._ortho_manager and self._ortho_manager()
        if manager is not None:
            with suppress(KeyError):
                manager.set_layer_hook("magic_brush_tools", None)

    # ortho view connection

    def _register_ortho_hook(self) -> weakref.ref | None:
        """Add connect_ortho_layer in a hook to the ortho view manager of the viewer. Returns a weak reference to the manager (None without
        napari-orthogonal-views)."""

        try:
            from napari_orthogonal_views.ortho_view_manager import _get_manager
        except ImportError:
            return None
        tools = weakref.ref(self)

        def magic_brush_hook(
            orig_layer: Labels, copied_layer: Labels
        ) -> list | None:
            if (current := tools()) is not None:
                return current.connect_ortho_layer(orig_layer, copied_layer)
            return None

        manager = _get_manager(self.viewer)
        manager.register_layer_hook(Labels, magic_brush_hook, name="magic_brush_tools")
        return weakref.ref(manager)

    def _sync_ortho(self) -> None:
        for sync in list(self._ortho_syncs.values()):
            sync()

    def connect_ortho_layer(
        self, orig_layer: Labels, copied_layer: Labels
    ) -> list:
        """Forward the mouse, the snapped brush and the keys of the copy of a layer
        in an orthogonal view to the editor of the layer (while it is linked)."""

        def editor() -> LabelEditor | None:
            return self.editors.get(orig_layer)

        def on_move(layer: Labels, event: Event) -> None:
            if (current := editor()) is not None:
                current.on_mouse_move(layer, event)

        def on_drag(layer: Labels, event: Event) -> Generator | None:
            if (current := editor()) is not None:
                return current.on_mouse_drag(layer, event)
            return None

        setattr(on_drag, EDITOR_CALLBACK, True)

        def key_handler(key: str) -> Callable:
            def handler(layer: Labels) -> None:
                if (current := editor()) is not None:
                    current.on_key(key, layer)

            setattr(handler, EDITOR_CALLBACK, True)
            return handler

        handlers = {key: key_handler(key) for key in KEYS}
        previous = {}

        def sync(event: Event | None = None) -> None:
            for key, binding in key_bindings(copied_layer).items():
                if not getattr(binding, EDITOR_CALLBACK, False):
                    previous[key] = binding
            current = editor()
            if current is None:
                set_special_paint_brush(copied_layer, None)
                set_key_bindings(copied_layer, previous)
                return
            set_special_paint_brush(copied_layer, current.brush_draw(copied_layer))
            copied_layer.brush_size = orig_layer.brush_size
            active = current.active_keys()
            set_key_bindings(
                copied_layer,
                {
                    key: handlers[key] if key in active else previous.get(key)
                    for key in KEYS
                },
            )

        connections = [
            (orig_layer.events.brush_size, sync),
            (orig_layer.events.visible, sync),
            (copied_layer.events.mode, sync),
        ]
        for signal, handler in connections:
            signal.connect(handler)

        self._ortho_syncs[copied_layer] = sync # when a layer is linked or unlinked, and when the editor's keys change
        QTimer.singleShot(0, sync) # call sync when hook is set
        copied_layer.mouse_move_callbacks.append(on_move)
        copied_layer.mouse_drag_callbacks.insert(0, on_drag)
        return connections


# install

def get_tools(viewer: Viewer) -> MagicBrushTools | None:
    """The magic brush tools of a viewer (None if they are not installed)."""

    tools = _TOOLS.get(id(viewer))
    return tools if tools is not None and tools.viewer is viewer else None


class MagicBrushWidget(MagicPanel):
    """The plugin's widget: the panel of new magic brush tools of the viewer
    (napari docks it, then it moves above the layer controls)."""

    def __init__(self, napari_viewer: Viewer) -> None:
        viewer = getattr(napari_viewer, '__wrapped__', napari_viewer)  # proxy
        uninstall(viewer)
        tools = MagicBrushTools(viewer)
        _TOOLS[id(viewer)] = tools
        super().__init__(tools)
        tools.panel = self


def install(viewer: Viewer) -> MagicBrushTools:
    """Dock the magic brush panel above the layer controls of a viewer (as the
    plugin menu does). Returns the tools of the viewer."""

    if (tools := get_tools(viewer)) is None:
        viewer.window.add_dock_widget(
            MagicBrushWidget(viewer), name='magic brush tools', area='left'
        )
        tools = get_tools(viewer)
    return tools


def uninstall(viewer: Viewer) -> None:
    """Remove the magic brush tools of a viewer (unlinking its labels layers)."""

    if (tools := get_tools(viewer)) is not None:
        tools.close()
