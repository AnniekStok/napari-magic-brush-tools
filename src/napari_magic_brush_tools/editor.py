"""Editor class and helpers for all event processing to enable label editing with snappy paint/eraser brushes."""

from collections.abc import Callable
from contextlib import suppress

import numpy as np
from napari.layers import Labels
from napari.utils import DirectLabelColormap
from napari.utils.notifications import show_info
from qtpy.QtCore import QTimer
from qtpy.QtWidgets import QApplication
from scipy import ndimage as ndi

from napari_magic_brush_tools.keybindings import (
    EDITOR_CALLBACK,
    ERASE_TOOL,
    FRAGMENT_TOOL,
    PAINT_TOOL,
    EditorKeys,
    PenTracker,
    key_bindings,
    set_key_bindings,
)
from napari_magic_brush_tools.region_growing import (
    MAX_PIXELS,
    grow_to_edges,
    pad_box,
    sphere_in,
    split_object,
    stroke_box,
    typical_radius,
)

# the napari mode of each tool (see keybindings for the tools and their keys)
TOOL_MODES = {ERASE_TOOL: 'erase', PAINT_TOOL: 'paint', FRAGMENT_TOOL: 'pan_zoom'}  # fragmentation mode will be shadowing pan_zoom since a new mode cannot easily be added.
BRUSH_TOOLS = (ERASE_TOOL, PAINT_TOOL)

# click actions
SELECT, SPLIT, CUT_OFF, MERGE = 'select', 'split', 'cut off', 'merge'
CLICK_ACTIONS = (SELECT, SPLIT, CUT_OFF, MERGE)

# helper layer that is not showing up in the layer's list, to preview the outline of the brush
HIDDEN_LAYER_KEY = '_magic_brush_tools_preview'

# value of the region in the (uint8) overlay, and its colors
REGION = 1
TRANSPARENT = np.zeros(4)
GREEN = np.array([0.0, 1.0, 0.0, 1.0])  # (a label without a color)
RED = np.array([1.0, 0.0, 0.0, 1.0])  # eraser

# fixed settings
SETTING_STEP = 0.05
EDGE = 0.4 # how far out to draw the line around nuclei
# a light smoothing of the labels where the brush changes them (the sigma of a
# Gaussian, in pixels of the finest axis of the brush; at most a tenth of the radius
# of the brush, so small brushes stay exact): no thin protrusions or notches
SMOOTHING = 1.0

# single gradients (nuclei) and double gradients (membranes) to distinguish two editing modes
NUCLEI, MEMBRANES = 'nuclei', 'membranes'
BOUNDARIES = (NUCLEI, MEMBRANES)

# Visualization of the preview
EDITED_OPACITY = 0.5

# usability/speed management
DRAG_THRESHOLD = 5 # number of screen pixels of mouse movement above which a click becomes a drag
HOVER_DELAY = 0.1 # quickly growing the brush size delays recomputing
LABEL_CACHE_BOXES = 16 # cache for lazy arrays

# replace the normal draw with a special draw function
def snap_brush(layer: Labels, draw: Callable | None) -> None:
    """Replace napari's _draw function with a custom one, or restore the original by providing draw=None"""

    if draw is None:
        layer.__dict__.pop('_draw', None)
    else:
        layer.__dict__['_draw'] = draw


class LabelEditor(EditorKeys):
    """Edits a labels layer with the mouse and keyboard.

    The outlines are shown in a helper Labels layer that is hidden from the layer
    list.

    Args:
        viewer: the napari viewer.
        image: intensity image (numpy or dask) with the shape of the labels.
        scale: pixel size (should match the edited layer).
    """

    def __init__(
        self, viewer, image, scale=None
    ):
        self.viewer = viewer
        # boxes of labels that are not a numpy array (see _labels)
        self._label_cache = {}
        self._writing = 0  # (the editor writes: the change events are its own)
        self.source = image
        self.edit_ndim = min(image.ndim, 3) # not more than 3
        self.target_layer = None
        # the position along the leading (not edited) axes, and the image there
        self.plane = None
        self.image = None
        self._set_plane(self._dims_plane())

        self.last_position = None  # data position of the mouse (in a 2D view)
        self.last_click = None  # (position, label) of the last plain click
        self.preview = None  # dict with the box and the mask of the outline
        # the outline of the brush under the mouse: (position and settings, box,
        # pixels that a click changes)
        self._hover = None
        # the layer under the mouse: the edited layer or its copy in an orthogonal
        # view (the brush spans its displayed plane, see _flat_axes)
        self._brush_layer = None
        # (updates the outline once quick changes of the settings stop)
        self._hover_timer = QTimer()
        self._hover_timer.setSingleShot(True)
        self._hover_timer.setInterval(int(HOVER_DELAY * 1000))
        self._hover_timer.timeout.connect(self._on_hover_timer)
        self._hover_force = False

        # tolerance of the region growing from the mouse 
        self.tolerance = 0.5
        # what the boundaries in the image are (see BOUNDARIES)
        self.boundary = NUCLEI
        # called with the new tolerance when it changes
        self.on_tolerance_changed: Callable | None = None
        # called when the editor's keys are bound or unbound
        self.on_keys_changed: Callable | None = None
        # the key bindings of the edited layer before the editor's
        self._previous_keys = {}
        self._color = None
        self._copies_pending = False  # (see _refresh_copies_later)
        # the magic brush tool in use (see TOOL_MODES; None: napari's own tools), and
        # what a click does with the fragment tool
        self.tool = None
        self._setting_tool = False  # (the editor sets the mode of the tool)
        self.click_action = SELECT
        # called when the tool changes
        self.on_tool_changed: Callable | None = None
        # (the opacity of the edited layer before editing, and while editing)
        self._opacities = None
        # pens: the outline stays where the pen was lifted (see keybindings.CONFIRM_MODIFIERS)
        self.pen = PenTracker()
        self._pen_outline = False
        self._pen_layer = None  # (the layer the pen touched: or its copy)
        self.pen.on_confirm = self._confirm_pen_outline
        self.pen.on_shortcut = self._claims_shortcut
        self.pen.on_key_press = self._on_key_press
        self._drag_callback = self.drag_callback()
        if (app := QApplication.instance()) is not None:
            app.installEventFilter(self.pen)

        spacing = (1.0,) * image.ndim if scale is None else scale
        self.overlay = Labels(
            np.zeros(self.image.shape, dtype=np.uint8),
            name='label editor overlay',
            scale=spacing[-self.edit_ndim :],
            opacity=1.0,
            blending='translucent_no_depth',
            metadata={HIDDEN_LAYER_KEY: True},
        )
        self.overlay.contour = 1
        self.overlay.visible = False  # only shown when there is an outline
        self._set_color(GREEN)

        self.viewer.layers.append(self.overlay)
        for emitter in self._layer_events():
            emitter.connect(self._schedule_layer_list_update)
        self.viewer.dims.events.current_step.connect(self._on_dims_changed)
        self._update_layer_list()

    def _layer_events(self):
        events = self.viewer.layers.events
        return (events.inserted, events.removed, events.moved)

    def _spacing(self) -> np.ndarray:
        """Pixel size (of the edited layer): regions are spheres (circles) in world
        units, so flat ellipsoids in pixels when the z resolution is low."""

        return np.asarray(self.overlay.scale, dtype=float)

    # the edited image

    def _dims_plane(self) -> tuple[int, ...]:
        """The position of the viewer along the leading (not edited) axes."""

        shape = self.source.shape[: self.source.ndim - self.edit_ndim]
        if not shape:
            return ()
        if self.target_layer is not None:
            coords = self.target_layer.world_to_data(self.viewer.dims.point)
        else:
            coords = self.viewer.dims.current_step[-self.source.ndim :]
        return tuple(
            int(np.clip(np.round(c), 0, n - 1))
            for c, n in zip(coords, shape, strict=False)
        )

    def _set_plane(self, plane: tuple[int, ...]) -> None:
        """Edit the image at another position along the leading axes."""

        if plane == self.plane:
            return
        self.plane = plane
        self.image = np.asarray(self.source[plane])  # (computes a dask array)
        self._label_cache.clear()

    def _on_dims_changed(self, event=None) -> None:
        plane = self._dims_plane()
        if plane != self.plane:
            self._set_plane(plane)
            self._update_hover(force=True)

    def _labels(self, box=None) -> np.ndarray:
        """The edited labels in a box of the current plane. dask and zarr lazy arrays
        are read once per box, until the labels change."""

        if box is None:
            box = tuple(slice(0, n) for n in self.image.shape)
        data = self.target_layer.data
        index = self.plane + tuple(box)
        if isinstance(data, np.ndarray):
            return data[index]
        key = (self.plane, tuple((s.start, s.stop) for s in box))
        cache = self._label_cache
        if key not in cache:
            while len(cache) >= LABEL_CACHE_BOXES:
                del cache[next(iter(cache))]
            cache[key] = np.asarray(data[index])
        return cache[key]

    def _label_at(self, position) -> int:
        return int(
            self._labels(tuple(slice(p, p + 1) for p in position)).flat[0]
        )

    def _on_labels_changed(self, event=None) -> None:
        """The labels changed (not by the editor, which updates the outline itself):
        update the outline (later: e.g. napari announces a paint before it writes)."""

        self._label_cache.clear()
        if not self._writing:
            self._schedule_hover(force=True, defer=True)

    # connection to the edited layer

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
        snap_brush(target_layer, self.brush_draw(target_layer))
        if target_layer.opacity > EDITED_OPACITY:
            self._opacities = (target_layer.opacity, EDITED_OPACITY)
            target_layer.opacity = EDITED_OPACITY
        self._on_dims_changed()
        self._update_keys()
        self.viewer.layers.selection.active = target_layer

    def _target_events(self):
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

    def _disconnect_target(self) -> None:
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
        snap_brush(target, None)
        if self._opacities is not None:
            before, during = self._opacities
            if target.opacity == during:  # (else the user changed it)
                target.opacity = before
            self._opacities = None
        self._hover = None
        self._hover_timer.stop()
        self._brush_layer = self._pen_layer = None
        self._label_cache.clear()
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
        for emitter in self._layer_events():
            with suppress(TypeError, ValueError):
                emitter.disconnect(self._schedule_layer_list_update)
        with suppress(TypeError, ValueError):
            self.viewer.dims.events.current_step.disconnect(
                self._on_dims_changed
            )
        if self.overlay in self.viewer.layers:
            self.viewer.layers.remove(self.overlay)

    def _follow_transform(self, event=None) -> None:
        """Follow the pixel size and position of the edited layer (the region
        growing depends on the pixel size)."""

        target = self.target_layer
        n = self.edit_ndim
        self.overlay.translate = tuple(target.translate)[-n:]
        if not np.array_equal(self.overlay.scale, tuple(target.scale)[-n:]):
            self.overlay.scale = tuple(target.scale)[-n:]
            self._update_hover(force=True)

    def active_tool(self, layer: Labels | None = None) -> str | None:
        """The magic brush tool in use in a layer (default: the edited layer; or its
        copy in an orthogonal view), None with napari's own tools."""

        layer = layer or self.target_layer
        tool = self.tool
        if layer is None or tool is None or layer.mode != TOOL_MODES[tool]:
            return None
        return tool

    def _fragment_tool(self) -> bool:
        """Whether the fragment tool is in use (see EDIT_MODE)."""

        return self.active_tool() == FRAGMENT_TOOL

    def set_tool(self, tool: str | None) -> None:
        """Use a magic brush tool (see TOOL_MODES; None: napari's own tools): the
        edited layer gets the mode of the tool."""

        target = self.target_layer
        if target is None:
            return
        if tool is not None:
            self._setting_tool = True
            try:
                target.mode = TOOL_MODES[tool]
            finally:
                self._setting_tool = False
            if target.mode != TOOL_MODES[tool]:  # (e.g. a hidden layer)
                tool = None
        self._set_tool(tool)

    def _set_tool(self, tool: str | None) -> None:
        self.tool = tool
        self.last_click = None
        self._update_hover(force=True)
        self._update_keys()
        if self.on_tool_changed is not None:
            self.on_tool_changed()

    def set_click_action(self, action: str) -> None:
        """What a click does with the fragment tool (see CLICK_ACTIONS)."""

        self.click_action = action
        self.last_click = None

    def _on_mode_changed(self, event=None) -> None:
        """Show the brush outline with the snapped tools only. Another mode (napari's
        own tools, or set by another plugin) leaves the magic brush tools."""

        self._refresh_copies_later()
        if self.tool is not None and not self._setting_tool:
            self._set_tool(None)
            return
        self._update_hover(force=True)
        self._update_keys()

    def _on_visible_changed(self, event=None) -> None:
        """Hiding the edited layer only hides the outline, showing it shows the
        outline again."""

        self._refresh_copies_later()
        self._refresh_overlay()
        self._update_keys()

    def _on_brush_changed(self, event=None) -> None:
        """The brush outline follows the brush size, n edit dims, preserve labels and
        the selected label."""

        self._refresh_copies_later()
        self._schedule_hover()

    #  overlay preview

    def _schedule_layer_list_update(self, event=None) -> None:
        QTimer.singleShot(0, self._update_layer_list)

    def _update_layer_list(self) -> None:
        """Keep the overlay on top of all layers and hide it in the layer list."""

        layers = self.viewer.layers
        if self.overlay not in layers:
            return
        # move above all normal layers
        index = layers.index(self.overlay)
        if any(
            not layer.metadata.get(HIDDEN_LAYER_KEY, False)
            for layer in list(layers)[index + 1 :]
        ):
            layers.move(index, len(layers))
            return  # the move triggers another update

        with suppress(AttributeError, RuntimeError):
            layer_list = self.viewer.window._qt_viewer.layers
            proxy = layer_list.model()
            for row in range(proxy.rowCount()):
                source_row = proxy.mapToSource(proxy.index(row, 0)).row()
                hidden = layers[source_row].metadata.get(
                    HIDDEN_LAYER_KEY, False
                )
                layer_list.setRowHidden(row, hidden)

    @staticmethod
    def _announce(layer: Labels) -> None:
        """Announce an in-place change of the data, so that the copies of the layer in
        the orthogonal views refresh (they share the array)."""

        layer.events.data(value=layer.data)

    def _refresh_copies_later(self) -> None:
        """Sync overlay colors to ortho view copies"""

        if not self._copies_pending:
            self._copies_pending = True
            QTimer.singleShot(0, self._refresh_copies)

    def _refresh_copies(self) -> None:
        self._copies_pending = False
        overlay = self.overlay
        if overlay in self.viewer.layers:
            overlay.events.colormap()
            overlay.events.visible()
            self._announce(overlay)

    def _refresh_overlay(self) -> None:
        """Show the changed overlay. The overlay is hidden while it is empty: its
        outlines would otherwise be recomputed for every slice, in every view, which
        makes navigating slow."""

        showing = self.preview is not None and (
            self.target_layer is None or self.target_layer.visible
        )
        if self.overlay.visible != showing:
            self.overlay.visible = showing  
        if showing:
            self.overlay.refresh()
            self._announce(self.overlay)

    def _set_color(self, color) -> None:
        color = np.asarray(color, dtype=float)
        if self._color is not None and np.array_equal(color, self._color):
            return
        self._color = color
        self.overlay.colormap = DirectLabelColormap(
            color_dict={None: TRANSPARENT, 0: TRANSPARENT, REGION: color}
        )

    def _set_preview(self, sl=None, mask=None) -> None:
        """Show a region (mask within sl) as the outline, or no outline. (The preview
        holds the box and the mask of the outline, to clear it.)"""

        if self.preview is not None:
            self.overlay.data[self.preview['slice']][self.preview['mask']] = 0
            self.preview = None
        if sl is not None and mask.any():
            self.overlay.data[sl][mask] = REGION
            self.preview = {'slice': sl, 'mask': mask}
        self._refresh_overlay()

    def outline_mask(self) -> np.ndarray:
        """The outline: what the brush paints / erases."""

        return self.overlay.data == REGION

    # the snapped paint brush and eraser 

    def _brush_tool(self) -> bool:
        """Whether the snapped eraser or paint brush is in use."""

        target = self.target_layer
        return (
            target is not None
            and target.visible
            and self.active_tool() in BRUSH_TOOLS
        )

    def _brush_value(self) -> int:
        """The value that the brush paints (0: the eraser)."""

        target = self.target_layer
        if target.mode == 'erase':
            return 0
        return int(target.selected_label)

    def _flat_axes(self) -> tuple[int, ...]:
        """The axes of the edited image that the brush does not span."""

        layer = self._brush_layer or self.target_layer
        n = self.edit_ndim
        if layer is None or layer.n_edit_dimensions >= n:
            return ()
        order = getattr(getattr(layer, '_slice_input', None), 'order', None)
        if order is None:
            return ()
        offset = layer.ndim - n
        painted = {
            d - offset for d in order[-max(layer.n_edit_dimensions, 2) :]
        }
        return tuple(i for i in range(n) if i not in painted)

    def _brush_spacing(self, flat=None) -> np.ndarray:
        """The pixel size along the axes that the brush spans."""

        flat = self._flat_axes() if flat is None else flat
        spacing = self._spacing()
        return spacing[[i for i in range(len(spacing)) if i not in flat]]

    def _radius(self) -> float:
        """The radius of napari's brush (world units, as napari paints it), limited
        to spheres of MAX_PIXELS pixels."""

        spacing = self._brush_spacing()
        radius = (np.floor(self.target_layer.brush_size / 2) + 0.5) * float(
            spacing.min()
        )
        return min(radius, typical_radius(MAX_PIXELS, spacing))

    def _brush_settings(self, value: int) -> tuple:
        target = self.target_layer
        return (
            value,
            self._radius(),
            self.tolerance,
            self.boundary,
            bool(target.preserve_labels),
            int(target.selected_label),
            self.plane,
            self._flat_axes(),
        )

    def _brush_region(self, position, value: int) -> tuple:
        """The region grown from position within the brush: its box, the pixels
        that painting value there changes and the outline.
        Painting takes the background and the label (with preserve labels), or any
        pixel. Erasing takes the selected label (with preserve labels), or any
        label."""

        target = self.target_layer
        preserve = bool(target.preserve_labels)
        if value == 0:
            selected = int(target.selected_label)

            def label_of(sl):
                if preserve and selected:
                    return self._labels(sl) == selected
                return self._labels(sl) != 0

            free = label_of
        else:

            def label_of(sl):
                return self._labels(sl) == value

            def free(sl):
                labels = self._labels(sl)
                return (labels == 0) | (labels == value)

        sl, grown, ball = self._grow(
            position, free if preserve or value == 0 else None
        )
        label = label_of(sl)
        if preserve or value == 0:
            ball &= free(sl)
        take = grown & ~label if value else grown
        change = (
            take
            if self._plain_brush()
            else self._smooth(sl, take, label_of, value != 0, ball)
        )
        outline = change | (grown & label) if value else change
        return sl, change, outline

    def _schedule_hover(
        self, force: bool = False, defer: bool = False
    ) -> None:
        """Update the outline after a change: right away, unless the last change was
        less than HOVER_DELAY ago."""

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
        """Outline what a click with the paint brush or eraser would paint / erase
        at the mouse."""

        position = self.last_position
        if not self._brush_tool() or position is None:
            self._hover = None
            if self.preview is not None:
                self._set_preview()
            return
        value = self._brush_value()
        key = (position, self._brush_settings(value))
        if not force and self._hover is not None and self._hover[0] == key:
            return
        sl, change, outline = self._brush_region(position, value)
        self._hover = (key, sl, change)
        if value:
            color = self.target_layer.get_color(value)
            self._set_color(GREEN if color is None else [*color[:3], 1.0])
        else:
            self._set_color(RED)
        self._set_preview(sl, outline)

    def brush_draw(self, layer: Labels) -> Callable:
        """The draw function of a layer (default or custom, depending on the active
        tool and target layer)."""

        def draw(new_label, last_cursor_coord, coordinates) -> None:
            if (
                self.target_layer is None
                or self.active_tool(layer) not in BRUSH_TOOLS
            ):
                type(layer)._draw(
                    layer, new_label, last_cursor_coord, coordinates
                )  # napari's own
            elif coordinates is not None:
                self._paint(
                    layer, int(new_label), last_cursor_coord, coordinates
                )

        return draw

    def _paint(
        self, layer: Labels, value: int, last, coordinates: list
    ) -> None:
        """Paint (erase: value 0) the region grown from the mouse, and along the way
        from the last mouse position (in steps of half the brush radius). A pen
        only moves the outline, and paints it with the CTRL/CMD key held."""

        n = self.edit_ndim
        end = np.asarray(coordinates, dtype=float)[-n:]
        self._brush_layer = layer
        pen = self.pen
        if pen.confirm:
            pressed = last is None or np.array_equal(last, coordinates)
            if pen.stylus and pressed:
                self._paint_outline(layer, value)
            return
        if pen.stylus:
            self.last_position = self._inside(end)
            self._pen_outline = True
            self._pen_layer = layer
            self._update_hover()
            return
        start = end if last is None else np.asarray(last, dtype=float)[-n:]
        spacing = self._spacing()
        step = max(self._radius() / 2, float(self._brush_spacing().max()))
        distance = np.linalg.norm((end - start) * spacing)
        count = max(int(np.ceil(distance / step)), 1)
        painted = set()
        for t in np.arange(1, count + 1) / count:
            position = self._inside(start + t * (end - start))
            if position is None or position in painted:
                continue
            painted.add(position)
            hover = self._hover
            key = (position, self._brush_settings(value))
            if hover is not None and hover[0] == key:
                sl, change = hover[1], hover[2]
            else:
                sl, change, _ = self._brush_region(position, value)
            self._hover = None  
            self._set_pixels(layer, sl, change, value)
        self.last_position = self._inside(end)
        self._update_hover(force=True)

    def _confirm_pen_outline(self) -> None:
        """Command pressed: paint (erase) the outline of the pen (also while the pen
        touches the screen: then in the undo step of the touch)."""

        if self._pen_outline and self._brush_tool():
            self._paint_outline(
                self._pen_layer or self.target_layer, self._brush_value()
            )

    def _paint_outline(self, layer: Labels, value: int) -> None:
        """Paint (erase: value 0) what the outline shows, and show it in all views
        right away (also while the pen touches: napari's paint event, which updates
        the orthogonal views, only comes when it is lifted)."""

        self._update_hover()  # (if the settings changed)
        hover = self._hover
        if hover is None or hover[0][1][0] != value:
            return
        _, sl, change = hover
        if self._set_pixels(layer, sl, change, value):
            self._announce(layer)
        self._update_hover(force=True)

    def _set_pixels(
        self, layer: Labels, sl, mask: np.ndarray, value: int
    ) -> bool:
        """Write value into a layer where mask (in the box sl of the edited image)
        is True, as napari's paint brush does (a masked paint of the box): one undo
        step and paint event (or a part of those of the current stroke).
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

    def _plain_brush(self) -> bool:
        """A tolerance of 1: the brush does not snap (napari's plain brush, as a ball
        in world units): no gradient, no region growing, no smoothing."""

        return self.tolerance >= 1

    def _grow(self, center, free):
        """Region growing from center up to the edges, within the brush, in the
        plane of the brush. Returns the box in the edited image,
        the region in it and the ball of the brush. The plain brush (see
        _plain_brush) takes all of the ball (where free)."""

        flat = self._flat_axes()
        ndim = self.image.ndim

        def lift(sl):  
            it = iter(sl)
            return tuple(
                slice(center[i], center[i] + 1) if i in flat else next(it)
                for i in range(ndim)
            )

        image = self.image[
            tuple(center[i] if i in flat else slice(None) for i in range(ndim))
        ]
        spacing = self._brush_spacing(flat)
        radius = self._radius()
        plane_center = tuple(c for i, c in enumerate(center) if i not in flat)
        if self._plain_brush():
            sl = stroke_box(plane_center, radius, spacing, image.shape)
            grown = sphere_in(sl, plane_center, radius, spacing)
            if free is not None:
                grown &= np.squeeze(free(lift(sl)), axis=flat)
        else:
            sl, grown = grow_to_edges(
                image,
                plane_center,
                radius,
                spacing,
                self.tolerance,
                free=None
                if free is None
                else lambda sl: np.squeeze(free(lift(sl)), axis=flat),
                edge=EDGE,
                membranes=self.boundary == MEMBRANES,
            )
        ball = sphere_in(sl, plane_center, radius, spacing)
        return (
            lift(sl),
            np.expand_dims(grown, flat),
            np.expand_dims(ball, flat),
        )

    def _smooth(
        self, sl, take: np.ndarray, label_of, grows: bool, reach: np.ndarray
    ) -> np.ndarray:
        """The smooth pixels of the brush stroke."""

        if not take.any():
            return take
        flat = self._flat_axes()
        spacing = self._spacing()
        finest = self._brush_spacing(flat).min()
        sigma = min(SMOOTHING, self._radius() / finest / 10)
        sigmas = [
            0.0 if i in flat else sigma * finest / s
            for i, s in enumerate(spacing)
        ]
        big, inner = pad_box(sl, np.ceil(3 * np.array(sigmas)), self.image.shape)
        label = label_of(big)
        after = label.copy()
        after[inner] = label[inner] | take if grows else label[inner] & ~take
        smooth = (
            ndi.gaussian_filter(after.astype(np.float32), sigmas, mode='nearest')[
                inner
            ]
            > 0.5
        )
        near = reach & ndi.binary_dilation(
            take,
            np.ones((3,) * take.ndim, dtype=bool),
            iterations=int(np.ceil(sigma)),
        )
        label = label[inner]
        change = near & (smooth & ~label if grows else ~smooth & label)
        return change if change.any() else take

    # tolerance and boundaries

    def change_tolerance(self, looser: bool) -> None:
        """, / .: stricter / more permissive region growing, by a step."""

        step = SETTING_STEP if looser else -SETTING_STEP
        self.set_tolerance(
            round(float(np.clip(self.tolerance + step, 0, 1)), 4)
        )

    def set_tolerance(self, tolerance: float) -> None:
        """Set the tolerance of the region growing (and update the outline)."""

        self.tolerance = tolerance
        if self.on_tolerance_changed is not None:
            self.on_tolerance_changed(tolerance)
        self._schedule_hover()

    def set_boundary(self, boundary: str) -> None:
        """Set what the boundaries in the image are (see BOUNDARIES; and update the
        outline)."""

        if boundary not in BOUNDARIES:
            raise ValueError(f'boundary must be one of {BOUNDARIES}')
        self.boundary = boundary
        self._schedule_hover()

    # split (Shift + click) 

    def split_label(
        self, label: int, a: tuple[int, ...], b: tuple[int, ...], delete=False
    ) -> int:
        """Split a label in two along the boundary (a bright or dark line) between
        a and b. The larger part keeps the label, the other part gets a new label,
        which is returned. With delete, the part of b is deleted instead (0 is
        returned)."""

        sl, mask = self.label_box(label)
        part_a, part_b = split_object(
            self.image, sl, mask, [a], [b], self._spacing()
        )
        if not delete and part_b.sum() > part_a.sum():
            part_b = part_a
        value = 0 if delete else self.new_label_value()
        self._write(sl, part_b, value)
        return value

    def merge_fragment(self, label: int, position: tuple[int, ...]) -> bool:
        """Merge the fragment of another label at position (its connected part, in
        the edited image) into label. Returns whether it did."""

        value = self._label_at(position)
        if value in (0, label):
            return False
        sl, mask = self.label_box(value)
        components, _ = ndi.label(
            mask, structure=np.ones((3,) * mask.ndim, dtype=bool)
        )
        local = tuple(p - s.start for p, s in zip(position, sl, strict=True))
        return self._write(sl, components == components[local], label)

    def _is_second_click(self, position, value: int) -> bool:
        """Whether a click (without Shift) completes the click action: a split / cut off in the label of the first click, or a
        merge of another label. Otherwise it is a first click (it selects)."""

        first = self.last_click
        if (
            self.click_action == SELECT
            or first is None
            or not first[1]
            or not value
            or position is None
            or position == first[0]
        ):
            return False
        if self.click_action == MERGE:
            return value != first[1]
        return value == first[1]

    def _second_click(self, position, value, delete: bool) -> None:
        """Shift + (right) click after a click in a label: in the same label, split
        it between the two clicks, in another label, merge the fragment under the mouse into the first label."""

        first = self.last_click
        if (
            position is None
            or value == 0
            or first is None
            or first[1] == 0
            or first[0] == position
        ):
            show_info(
                'Click in a label, then Shift + click in another part of it (split)'
                ' or in another label (merge).'
            )
            return
        if first[1] != value:
            if delete:
                show_info(
                    'Shift + right click deletes a part of the label clicked '
                    'before: click in it first.'
                )
            else: 
                self.merge_fragment(first[1], position)
            return
        self.split_label(value, first[0], position, delete)
        self.last_click = None

    # editing the labels 

    def _write(self, sl, mask: np.ndarray, value: int) -> bool:
        """Mimic everything that happens for a normal paint event: write value into the edited layer where mask (in the box sl) is True, as
        one undo step and one paint event (see _set_pixels), and update all views."""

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
        self._announce(target)
        return True

    def new_label_value(self) -> int:
        """A new label: the layer's own or the largest label + 1."""

        target = self.target_layer
        if callable(getattr(target, 'new_label', None)):
            target.new_label()
            return int(target.selected_label)
        return (
            int(np.asarray(target.data.max())) + 1
        )  # dask array

    def label_box(self, label: int):
        """Bounding box and mask of a label (in the edited plane), None if it does
        not exist."""

        coords = np.nonzero(self._labels() == label)
        if len(coords[0]) == 0:
            return None
        sl = tuple(slice(int(c.min()), int(c.max()) + 1) for c in coords)
        mask = np.zeros([s.stop - s.start for s in sl], dtype=bool)
        mask[tuple(c - s.start for c, s in zip(coords, sl, strict=True))] = (
            True
        )
        return sl, mask

    # mouse 

    def _data_position(self, event) -> tuple[int, ...] | None:
        """Position (in the edited plane) under the mouse in a 2D view, None in 3D or
        out of bounds."""

        if len(event.dims_displayed) == 3:
            return None
        coords = self.target_layer.world_to_data(event.position)
        return self._inside(coords[-self.edit_ndim :])

    def _inside(self, coords) -> tuple[int, ...] | None:
        """The pixel at coords (in the edited plane), None outside of the image."""

        position = tuple(int(np.round(c)) for c in coords)
        if any(
            p < 0 or p >= n
            for p, n in zip(position, self.image.shape, strict=True)
        ):
            return None
        return position

    def on_mouse_move(self, layer: Labels, event) -> None:
        """Follow the mouse (outline the brush) on the layer"""

        target = self.target_layer
        if target is None or not target.visible:
            return
        if self._pen_outline:
            if (
                self.pen.near
            ):  
                return
            self._pen_outline = False 
        self._brush_layer = layer
        self.last_position = self._data_position(event)
        self._update_hover()

    def on_mouse_drag(self, layer: Labels, event):
        """With the fragment tool, a click (not a drag, which pans) makes the clicked
        label the current label, Shift + (right) click splits it or merges another
        label into it. These clicks are the tool's own: other handlers do
        not get them. Clicks with Ctrl/Cmd or Alt are left to the other handlers."""

        target = self.target_layer
        if target is None or not self._fragment_tool() or not target.visible:
            return
        previous_label = target.selected_label
        modifiers = set(event.modifiers)
        if modifiers & {'Control', 'Meta', 'Alt'}:
            return
        shift = 'Shift' in modifiers
        if event.button != 1 and not (event.button == 2 and shift):
            return
        self._claim_press(layer)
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
            if value is None:  # (outside of the image)
                return
        start = np.asarray(getattr(event, 'pos', (0, 0)), dtype=float)
        dragged = False
        yield
        while event.type == 'mouse_move':
            pos = np.asarray(getattr(event, 'pos', start), dtype=float)
            dragged = dragged or np.abs(pos - start).max() > DRAG_THRESHOLD
            yield
        if dragged:
            return
        value = int(value or 0)
        first = self.last_click
        if shift:
            self._second_click(position, value, delete=event.button == 2)
        elif self._is_second_click(position, value):
            self._second_click(position, value, self.click_action == CUT_OFF)
        else:
            target.selected_label = value
            self.last_click = (position, value)
            return
        # the label of the first click (which keeps its part, or into which the
        # other label merged) stays current
        if first is not None and first[1]:
            target.selected_label = first[1]
        else:
            target.selected_label = previous_label

    def drag_callback(self) -> Callable:
        """A mouse drag callback for the edited layer or a copy (see on_mouse_drag),
        marked as the editor's (see _claim_press)."""

        def callback(layer, event):
            return self.on_mouse_drag(layer, event)

        setattr(callback, EDITOR_CALLBACK, True)
        return callback

    @staticmethod
    def _claim_press(layer: Labels) -> None:
        """Keep the drag callbacks of the layer after the editor's (e.g. clicks of
        other plugins) from also handling this press: napari runs them from the
        list right after the editor's, they are taken out until it is done."""

        callbacks = layer.mouse_drag_callbacks
        index = next(
            (
                i
                for i, f in enumerate(callbacks)
                if getattr(f, EDITOR_CALLBACK, False)
            ),
            None,
        )
        if index is None or index == len(callbacks) - 1:
            return
        rest = callbacks[index + 1 :]
        del callbacks[index + 1 :]

        def restore():
            callbacks.extend(f for f in rest if f not in callbacks)

        QTimer.singleShot(0, restore)
