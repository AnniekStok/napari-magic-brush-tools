"""The label editor of a labels layer that is linked to an intensity image.

The editor connects to the events of the edited layer (mouse, keys, mode and
settings), shows the outlines of the tools in a helper labels layer (the overlay,
hidden from the layer list) and writes the edits into the layer as napari's paint
brush does (undo steps and paint events). The tools themselves are mixed in:

- brush.Brush: the snapped eraser and paint brush (Shift+1, Shift+2).
- fragment.Fragment: splitting and merging labels (Shift+3).
- dilate_erode_smooth.DilateErodeSmooth: dilating, eroding and smoothing a label
  (Shift+4).
- keybindings.EditorKeys: the keys.
"""

from collections.abc import Callable, Generator
from contextlib import suppress

import numpy as np
from napari.layers import Labels
from napari.utils import DirectLabelColormap
from napari.utils.events import Event
from napari.viewer import Viewer
from qtpy.QtCore import QTimer
from qtpy.QtWidgets import QApplication

from napari_magic_brush_tools.brush import Brush, set_special_paint_brush
from napari_magic_brush_tools.dilate_erode_smooth import DilateErodeSmooth
from napari_magic_brush_tools.fragment import Fragment
from napari_magic_brush_tools.keybindings import (
    EDITOR_CALLBACK,
    ERASE_TOOL,
    FRAGMENT_TOOL,
    MORPH_TOOL,
    PAINT_TOOL,
    EditorKeys,
    PenTracker,
    key_bindings,
    set_key_bindings,
)

# the napari mode of each tool (the fragment tool and the dilate / erode / smooth
# tool use pan_zoom, since a new mode cannot easily be added)
TOOL_MODES = {
    ERASE_TOOL: 'erase',
    PAINT_TOOL: 'paint',
    FRAGMENT_TOOL: 'pan_zoom',
    MORPH_TOOL: 'pan_zoom',
}


class LabelEditor(Brush, DilateErodeSmooth, Fragment, EditorKeys):
    """Edits a labels layer with the mouse and keyboard.

    Args:
        viewer (Viewer): the napari viewer.
        image (np.ndarray): the intensity image (numpy or dask) with the shape of the
            labels. Up to 3 trailing axes are edited, the leading ones (e.g. time)
            follow the viewer.
        scale (tuple[float, ...], optional): the pixel size (of the edited layer).
    """

    def __init__(
        self,
        viewer: Viewer,
        image: np.ndarray,
        scale: tuple[float, ...] | None = None,
    ) -> None:
        self.viewer = viewer
        self.source = image
        self.edit_ndim = min(image.ndim, 3)
        self.target_layer = None
        self.image_layer = None  # set by MagicBrushTools
        self._label_cache = {}
        self._writing = 0
        self.plane = None
        self.image = None
        self._update_plane()

        self.last_position = None  # data position of the mouse
        self.preview = None  # the box and mask of the outline in the overlay
        self._brush_layer = None # the layer being edited (can be ortho view copy)
        self._hover_timer = QTimer() # to set an update delay in case of quick successive brush size changes
        self._hover_timer.setSingleShot(True)
        self._hover_timer.setInterval(100)
        self._hover_timer.timeout.connect(self._on_hover_timer)
        self._hover_force = False

        self.tool = None # the currently used tool
        self._setting_tool = False  # the editor sets the mode of the tool
        self.on_tool_changed: Callable | None = None
        self.on_keys_changed: Callable | None = None

        self._previous_keys = {} # existing keybindings on the edited layer
        self._colors = None  # the colors of the two outlines
        self._copies_pending = False
        self._drag_callback = self.drag_callback()

        # initialize the tools
        self._init_brush()
        self._init_morph()
        self._init_fragment()

        # key presses and pens
        self.pen = PenTracker()
        self.pen.on_confirm = self._confirm_pen_outline
        self.pen.on_shortcut = self._claims_shortcut
        self.pen.on_key_press = self._on_key_press
        if (app := QApplication.instance()) is not None:
            app.installEventFilter(self.pen)

        # Create a hidden layer that is just for previewing the to be painted outlines
        spacing = (1.0,) * image.ndim if scale is None else scale
        self.preview_layer = Labels(
            np.zeros(self.image.shape, dtype=np.uint8),
            name='label editor overlay',
            scale=spacing[-self.edit_ndim :],
            opacity=1.0,
            blending='translucent_no_depth',
            metadata={'_magic_brush_tools_preview': True},
        )
        self.preview_layer.contour = 1
        self.preview_layer.visible = False  # only shown when there is an outline
        self._set_color([0.0, 1.0, 0.0, 1.0])
        self.viewer.layers.append(self.preview_layer)
        events = self.viewer.layers.events
        for emitter in (events.inserted, events.removed, events.moved):
            emitter.connect(self._schedule_layer_list_update)
        self.viewer.dims.events.current_step.connect(self._on_dims_changed)
        self._update_layer_list()

    def _spacing(self) -> np.ndarray:
        """The voxel size of the edited image."""

        return np.asarray(self.preview_layer.scale, dtype=float)

    def _flat_axes(self) -> tuple[int, ...]:
        """Returns the axes of the edited image that the brush does not span. The brush 
        can paint in two or three dimensions."""

        layer = self._brush_layer or self.target_layer
        n = self.edit_ndim
        if layer is None or layer.n_edit_dimensions >= n:
            return ()
        # dimension order in napari
        order = getattr(getattr(layer, '_slice_input', None), 'order', None)
        if order is None:
            return ()
        offset = layer.ndim - n
        painted = {
            d - offset for d in order[-max(layer.n_edit_dimensions, 2) :]
        }
        return tuple(i for i in range(n) if i not in painted)

    # the edited image and labels

    def _update_plane(self) -> bool:
        """Follow the position of the viewer along the leading (not edited) axes (e.g. 
        time or z, if painting in 2D). Returns whether it changed."""

        shape = self.source.shape[: self.source.ndim - self.edit_ndim]
        if not shape:
            plane = ()
        else:
            if self.target_layer is not None:
                coords = self.target_layer.world_to_data(
                    self.viewer.dims.point
                )
            else:
                coords = self.viewer.dims.current_step[-self.source.ndim :]
            plane = tuple(
                int(np.clip(np.round(c), 0, n - 1))
                for c, n in zip(coords, shape, strict=False)
            )
        if plane == self.plane:
            return False
        self.plane = plane
        self.image = np.asarray(self.source[plane])  # for dask array
        self._label_cache.clear()
        return True

    def _on_dims_changed(self, event: Event | None = None) -> None:
        if self._update_plane():
            self._update_hover(force=True)

    def _labels(self, box: tuple[slice, ...] | None = None) -> np.ndarray:
        """The edited labels in a box of the current plane. Lazy arrays (dask, zarr)
        are read once per box (the last 16 boxes are kept until the labels
        change)."""

        if box is None:
            box = tuple(slice(0, n) for n in self.image.shape)
        data = self.target_layer.data
        index = self.plane + tuple(box) # the current plane and the region in the plane (by box)
        if isinstance(data, np.ndarray):
            return data[index] # return the region, no caching necessary for numpy

        # for lazy arrays, keep a cache, then return the region
        key = (self.plane, tuple((s.start, s.stop) for s in box))
        cache = self._label_cache
        if key not in cache:
            while len(cache) >= 16:
                del cache[next(iter(cache))]
            cache[key] = np.asarray(data[index])
        return cache[key]

    def _label_at(self, position: tuple[int, ...]) -> int:
        """The label value at a given position"""
        return int(
            self._labels(tuple(slice(p, p + 1) for p in position)).flat[0]
        )

    def label_box(
        self,
        label: int,
        flat: tuple[int, ...] = (),
        position: tuple[int, ...] | None = None,
    ) -> tuple[tuple[slice, ...], np.ndarray] | None:
        """The bounding box and mask of a label (along the flat axes only in the
        plane of position), None if it does not exist."""

        # construct full box, but flat axes just get a single position in the plane
        box = tuple(
            slice(position[i], position[i] + 1) if i in flat else slice(0, n)
            for i, n in enumerate(self.image.shape)
        )
        # coords with label value in the box
        coords = np.nonzero(self._labels(box) == label)
        if len(coords[0]) == 0:
            return None
        # convert to full image coordinates
        coords = [c + b.start for c, b in zip(coords, box, strict=True)]
        # calculate minimum bounding box
        sl = tuple(slice(int(c.min()), int(c.max()) + 1) for c in coords)
        # create boolean area of the size of minimum bounding box, set to True where the
        # label exists
        mask = np.zeros([s.stop - s.start for s in sl], dtype=bool)
        mask[tuple(c - s.start for c, s in zip(coords, sl, strict=True))] = (
            True
        )
        return sl, mask

    def new_label_value(self) -> int:
        """A new label: the layer's own new label, or the largest label + 1."""

        target = self.target_layer
        if callable(getattr(target, 'new_label', None)):
            target.new_label()
            return int(target.selected_label)
        return int(np.asarray(target.data.max())) + 1

    def _on_labels_changed(self, event: Event | None = None) -> None:
        """The labels changed by something else, update the outline after the paint is written."""

        self._label_cache.clear()
        if not self._writing:
            self._schedule_hover(force=True, defer=True)

    # writing the labels

    def _set_pixels(
        self,
        layer: Labels,
        sl: tuple[slice, ...],
        mask: np.ndarray,
        value: int,
    ) -> bool:
        """Write value into a layer where mask (in the box sl of the edited image) is
        True, as a normal napari paint event, so it writes to the same undo history as well. 
        Returns whether anything was written."""

        if not mask.any():
            return False
        preserve = layer.preserve_labels
        n = self.edit_ndim
        key = tuple(slice(p, p + 1) for p in self.plane) + tuple(sl)
        dims = list(range(layer.ndim - n, layer.ndim))
        self._writing += 1
        try:
            with layer.events.preserve_labels.blocker():
                layer.preserve_labels = False
                layer._paint_region_with_mask(key, mask, value, dims)
                layer.preserve_labels = preserve
        finally:
            self._writing -= 1
            self._label_cache.clear()
        return True

    def _write(
        self, sl: tuple[slice, ...], mask: np.ndarray, value: int
    ) -> bool:
        """Write value into the edited layer where mask (in the box sl) is True, as
        one undo step and paint event, and update all views. Returns whether
        anything was written."""

        if not mask.any():
            return False
        target = self.target_layer
        selected = target.selected_label
        with target.events.selected_label.blocker():
            target.selected_label = value
            try:
                self._set_pixels(target, sl, mask, value)
            finally:
                target.selected_label = selected
        target.events.data(value=target.data)  # updates the orthogonal views
        return True

    # connection to the edited layer

    def _target_events(self) -> tuple:
        events = self.target_layer.events
        return (
            (events.mode, self._on_mode_changed),
            (events.visible, self._on_visible_changed),
            (events.scale, self._follow_transform),
            (events.translate, self._follow_transform),
            (events.preserve_labels, self._on_brush_changed),
            (events.brush_size, self._on_brush_changed),
            (events.selected_label, self._on_brush_changed),
            (events.n_edit_dimensions, self._on_brush_changed),
            (events.paint, self._on_labels_changed),
            (events.data, self._on_labels_changed),
        )

    def set_target(self, target_layer: Labels | None) -> None:
        """Connect the mouse and key handlers to a (new) layer, and snap its paint
        brush and eraser to the edges."""

        self._disconnect_target()
        if target_layer is None:
            return
        if target_layer.data.shape != self.source.shape:
            raise ValueError(
                'The labels layer must have the shape of the image.'
            )

        self.target_layer = target_layer
        self._follow_transform()
        target_layer.mouse_move_callbacks.append(self.on_mouse_move)
        target_layer.mouse_drag_callbacks.insert(0, self._drag_callback)
        self._previous_keys = key_bindings(target_layer)
        for emitter, callback in self._target_events():
            emitter.connect(callback)
        set_special_paint_brush(target_layer, self.brush_draw(target_layer))
        # make an opaque edited layer translucent, so that the image shows
        # through (a lower opacity chosen by the user is kept)
        if target_layer.opacity == 1:
            target_layer.opacity = 0.7
        self._on_dims_changed()
        self._update_keys()
        self.viewer.layers.selection.active = target_layer

    def _disconnect_target(self) -> None:
        """Remove all special mouse and key connectons and speical tool behavior."""
        target = self.target_layer
        if target is None:
            return
        with suppress(ValueError):
            target.mouse_move_callbacks.remove(self.on_mouse_move)
        with suppress(ValueError):
            target.mouse_drag_callbacks.remove(self._drag_callback)
        set_key_bindings(target, self._previous_keys)
        for emitter, callback in self._target_events():
            with suppress(TypeError, ValueError):
                emitter.disconnect(callback)
        set_special_paint_brush(target, None)
        self._hover = None
        self._hover_timer.stop()
        self._brush_layer = self._pen_layer = None
        self._label_cache.clear()
        self._morph = self._split = self._fragment_shown = None
        self._set_preview()
        self.target_layer = None
        if self.on_keys_changed is not None:
            self.on_keys_changed()

    def close(self) -> None:
        """Disconnect from the edited layer and remove the overlay."""

        self._disconnect_target()
        self._hover_timer.stop()
        if (app := QApplication.instance()) is not None:
            app.removeEventFilter(self.pen)
        events = self.viewer.layers.events
        for emitter in (events.inserted, events.removed, events.moved):
            with suppress(TypeError, ValueError):
                emitter.disconnect(self._schedule_layer_list_update)
        with suppress(TypeError, ValueError):
            self.viewer.dims.events.current_step.disconnect(
                self._on_dims_changed
            )
        if self.preview_layer in self.viewer.layers:
            self.viewer.layers.remove(self.preview_layer)

    def _follow_transform(self, event: Event | None = None) -> None:
        """Follow the pixel size and position of the edited layer."""

        target = self.target_layer
        n = self.edit_ndim
        self.preview_layer.translate = tuple(target.translate)[-n:]
        if not np.array_equal(self.preview_layer.scale, tuple(target.scale)[-n:]):
            self.preview_layer.scale = tuple(target.scale)[-n:]
            self._update_hover(force=True)

    # tools

    def active_tool(self, layer: Labels | None = None) -> str | None:
        """The magic brush tool in use in a layer or its ortho view copy, returns None if 
        one of napari's own tools is in use. """

        layer = layer or self.target_layer
        tool = self.tool
        if layer is None or tool is None or layer.mode != TOOL_MODES[tool]:
            return None
        return tool

    def set_tool(self, tool: str | None) -> None:
        """Set one of the special tools, and corresponding mode from TOOL_MODES."""

        target = self.target_layer
        if target is None:
            return
        if tool is not None:
            self._setting_tool = True
            try:
                target.mode = TOOL_MODES[tool]
            finally:
                self._setting_tool = False
            if target.mode != TOOL_MODES[tool]:
                tool = None
        self._set_tool(tool)

    def _set_tool(self, tool: str | None) -> None:
        """Set the tool and update preview and keys."""
        self.tool = tool
        self.last_click = None
        self._update_hover(force=True)
        self._update_keys()
        if self.on_tool_changed is not None:
            self.on_tool_changed()

    def _on_mode_changed(self, event: Event | None = None) -> None:
        """Another mode (napari's own tools, or set by another plugin) leaves the
        magic brush tools."""

        self._refresh_copies_later()
        if self.tool is not None and not self._setting_tool:
            # deactivate magic brush tool and return
            self._set_tool(None)
            return
        # hide preview overlay
        self._update_hover(force=True)
        self._update_keys()

    def _on_visible_changed(self, event: Event | None = None) -> None:
        """Hiding the edited layer only hides the outline, showing it shows the
        outline again."""

        self._refresh_copies_later()
        self._refresh_overlay()
        if self.target_layer.visible:
            self._schedule_hover()
        self._update_keys()

    def _on_brush_changed(self, event: Event | None = None) -> None:
        """The outline follows the brush size, n edit dims, preserve labels and the
        selected label."""

        self._refresh_copies_later()
        self._schedule_hover()

    # the outline

    def _schedule_hover(
        self, force: bool = False, defer: bool = False
    ) -> None:
        """Update the outline after a change: right away, unless the last change was
        less than 100 ms ago, then once the changes stop."""

        self._hover_force |= force
        if defer or self._hover_timer.isActive():
            self._hover_timer.start()
            return
        self._hover_force = False
        self._update_hover(force=force)
        self._hover_timer.start()

    def _on_hover_timer(self) -> None:
        force, self._hover_force = self._hover_force, False
        if self.target_layer is not None:
            self._update_hover(force=force)

    def _update_hover(self, force: bool = False) -> None:
        """Update the outline of the tool in use: the label of the morph tool, the label 
        or split of the fragment tool, or the region of the paint brush or eraser at the mouse."""

        target = self.target_layer
        tool = self.active_tool()
        visible = target is not None and target.visible
        if (
            target is not None
            and not visible
            and tool in (FRAGMENT_TOOL, MORPH_TOOL)
        ):
            return
        if visible and tool == MORPH_TOOL:
            self._update_morph(force=force)
            return
        self._morph = None
        if visible and tool == FRAGMENT_TOOL:
            self._update_fragment(force=force)
            return
        self._fragment_shown = None
        if self._split is not None:
            self._set_split(None)
        self._update_brush(force=force)

    def _set_color(
        self, color: list | np.ndarray, second: list | np.ndarray | None = None
    ) -> None:
        """The color of the outline(s)."""

        colors = np.array(
            [color, color if second is None else second], dtype=float
        )
        if self._colors is not None and np.array_equal(colors, self._colors):
            return
        self._colors = colors
        self.preview_layer.colormap = DirectLabelColormap(
            color_dict={
                None: np.zeros(4),
                0: np.zeros(4),
                1: colors[0],
                2: colors[1],
            }
        )

    def _set_preview(
        self,
        sl: tuple[slice, ...] | None = None,
        mask: np.ndarray | None = None,
        second: np.ndarray | None = None,
    ) -> None:
        """Show a region as the outline, and a second region in its own color, or no outline."""

        if self.preview is not None:
            self.preview_layer.data[self.preview['slice']][self.preview['mask']] = 0
            self.preview = None
        if second is not None:
            mask = mask & ~second
        both = mask if second is None else mask | second
        if sl is not None and both.any():
            self.preview_layer.data[sl][mask] = 1
            if second is not None:
                self.preview_layer.data[sl][second] = 2
            self.preview = {'slice': sl, 'mask': both}
        self._refresh_overlay()

    def outline_mask(self, second: bool = False) -> np.ndarray:
        """The outline or optionally the second outline for the part to be split."""

        return self.preview_layer.data == (2 if second else 1)

    def _refresh_overlay(self) -> None:
        """Show the changed overlay. The overlay is hidden while it is empty."""

        showing = self.preview is not None and (
            self.target_layer is None or self.target_layer.visible
        )
        if self.preview_layer.visible != showing:
            self.preview_layer.visible = showing
        if showing:
            self.preview_layer.refresh()
            self.preview_layer.events.data(value=self.preview_layer.data)

    def _refresh_copies_later(self) -> None:
        """Update the copies of the overlay in the orthogonal views once the current changes are done."""

        if not self._copies_pending:
            self._copies_pending = True
            QTimer.singleShot(0, self._refresh_copies)

    def _refresh_copies(self) -> None:
        self._copies_pending = False
        overlay = self.preview_layer
        if overlay in self.viewer.layers:
            overlay.events.colormap()
            overlay.events.visible()
            overlay.events.data(value=overlay.data)

    def _schedule_layer_list_update(self, event: Event | None = None) -> None:
        QTimer.singleShot(0, self._update_layer_list)

    def _update_layer_list(self) -> None:
        """Keep the preview as an overlay on top of all layers and hide it in the layer list."""

        layers = self.viewer.layers
        if self.preview_layer not in layers:
            return
        key = '_magic_brush_tools_preview'
        index = layers.index(self.preview_layer)
        if any(
            not layer.metadata.get(key, False)
            for layer in list(layers)[index + 1 :]
        ):
            layers.move(index, len(layers))
            return  # move triggers another update
        with suppress(AttributeError, RuntimeError):
            layer_list = self.viewer.window._qt_viewer.layers
            proxy = layer_list.model()
            for row in range(proxy.rowCount()):
                source_row = proxy.mapToSource(proxy.index(row, 0)).row()
                hidden = layers[source_row].metadata.get(key, False)
                layer_list.setRowHidden(row, hidden)

    # mouse

    def _inside(self, coords: np.ndarray) -> tuple[int, ...] | None:
        """The pixel at coords (in the edited plane), None outside of the image."""

        position = tuple(int(np.round(c)) for c in coords)
        if any(
            p < 0 or p >= n
            for p, n in zip(position, self.image.shape, strict=True)
        ):
            return None
        return position

    def _data_position(self, event: Event) -> tuple[int, ...] | None:
        """The pixel under the mouse in a 2D view, None in 3D or outside of the
        image."""

        if len(event.dims_displayed) == 3:
            return None
        coords = self.target_layer.world_to_data(event.position)
        return self._inside(coords[-self.edit_ndim :])

    def on_mouse_move(self, layer: Labels, event: Event) -> None:
        """Follow the mouse on a layer (the edited layer or its copy)."""

        target = self.target_layer
        if target is None or not target.visible:
            return
        if self._pen_outline:
            if self.pen.near:
                return
            self._pen_outline = False
        self._brush_layer = layer
        self.last_position = self._data_position(event)
        self._update_hover()

    def on_mouse_drag(self, layer: Labels, event: Event) -> Generator | None:
        """Clicks of the fragment tool and of the morph tool.

        With the fragment tool, a click makes the clicked label the selected label, Shift + (right) click splits it or merges another
        label into it. With the morph tool, a click on a label selects it. These specific clicks 
        should only go to the tool and not to other handlers."""

        target = self.target_layer
        tool = self.active_tool()
        if (
            target is None
            or tool not in (FRAGMENT_TOOL, MORPH_TOOL)
            or not target.visible
        ):
            return
        modifiers = set(event.modifiers)
        if modifiers & {'Control', 'Meta', 'Alt'}:
            # these do not belong to the morph or fragment tool, so return and let other potential handlers receive them
            return
        shift = 'Shift' in modifiers and tool == FRAGMENT_TOOL
        if event.button != 1 and not (event.button == 2 and shift):
            return

        # don't invoke other callbacks too early until done processing this with the editor.
        callbacks = layer.mouse_drag_callbacks
        index = next(
            (
                i
                for i, f in enumerate(callbacks)
                if getattr(f, EDITOR_CALLBACK, False)
            ),
            None,
        )
        if index is not None and index < len(callbacks) - 1:
            rest = callbacks[index + 1 :]
            del callbacks[index + 1 :]
            # restore at next event loop, after handling the current press is finished
            QTimer.singleShot(
                0,
                lambda: callbacks.extend(
                    f for f in rest if f not in callbacks
                ),
            )

        # the label under the mouse
        self._brush_layer = layer  # the plane of a split / merge
        position = self._data_position(event)
        if position is not None:
            value = self._label_at(position)
        else:  # 3D view
            value = layer.get_value(
                event.position,
                view_direction=event.view_direction,
                dims_displayed=event.dims_displayed,
                world=True,
            )
            if value is None:  # outside of the image
                return

        # a drag (more than 5 screen pixels) pans: no click
        start = np.asarray(getattr(event, 'pos', (0, 0)), dtype=float)
        dragged = False
        yield
        while event.type == 'mouse_move':
            pos = np.asarray(getattr(event, 'pos', start), dtype=float)
            dragged = dragged or np.abs(pos - start).max() > 5
            yield
        if dragged:
            return

        value = int(value or 0)
        if tool == MORPH_TOOL:
            if value:
                target.selected_label = value
            return
        self.fragment_click(position, value, shift, right=event.button == 2)

    def drag_callback(self) -> Callable:
        """A mouse drag callback for the edited layer or a copy, marked as the editor's."""

        def callback(layer: Labels, event: Event) -> Generator | None:
            return self.on_mouse_drag(layer, event)

        setattr(callback, EDITOR_CALLBACK, True)
        return callback
