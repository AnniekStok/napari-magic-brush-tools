"""The 'magic' eraser (Shift+1) and paint brush (Shift+2) that snap to boundaries in the 
connected image, within the disk or ellipsoid ball brush region. The brush 
The to be painted or erased area is shown by outlines in a hidden labels layer. The tolerance
to determine the 'flat' pixels in the gradient image can be adjusted with the slider. 
Painting and erasing respect the 'preserve labels' option and follow the 'n edit dims' 
settings. 

Since a pen (e.g. an Apple Pencil) does not hover, it would paint immediately without 
showing the preview. To workaround this, drawing by pen moves the preview, and the Control/CMD
key confirms the paint.

Brush is mixed into editor.LabelEditor.
"""

from collections.abc import Callable

import numpy as np
from napari.layers import Labels
from scipy import ndimage as ndi

from napari_magic_brush_tools.keybindings import ERASE_TOOL, PAINT_TOOL
from napari_magic_brush_tools.region_growing import (
    grow_to_edges,
    pad_box,
    sphere_in,
    stroke_box,
    typical_radius,
)


def set_special_paint_brush(layer: Labels, draw: Callable | None) -> None:
    """Replace napari's paint function (_draw) of a layer with a custom one, or
    restore napari's with draw=None."""

    if draw is None:
        layer.__dict__.pop('_draw', None)
    else:
        layer.__dict__['_draw'] = draw


class Brush:
    """The snapped eraser and paint brush of a LabelEditor."""

    def _init_brush(self) -> None:
        self.tolerance = 0.5
        self.boundary = 'nuclei'
        self.on_tolerance_changed: Callable | None = None
        self._hover = None
        self._pen_outline = False
        self._pen_layer = None

    def _brush_tool(self) -> bool:
        """Whether the snapped eraser or paint brush is in use."""

        target = self.target_layer
        return (
            target is not None
            and target.visible
            and self.active_tool() in (ERASE_TOOL, PAINT_TOOL)
        )

    def _brush_value(self) -> int:
        """The value that the brush paints."""

        target = self.target_layer
        return 0 if target.mode == 'erase' else int(target.selected_label)

    def _brush_radius(self) -> float:
        """The radius of napari's brush, in world units, with a maximum."""

        flat = self._flat_axes()
        spacing = np.delete(self._spacing(), flat)
        radius = (np.floor(self.target_layer.brush_size / 2) + 0.5) * float(
            spacing.min()
        )
        return min(radius, typical_radius(2_000_000, spacing))

    def _brush_key(self, position: tuple[int, ...], value: int) -> tuple:
        """Everything that the region of the brush at position depends on: the
        outline should be computed again only when it changes."""

        target = self.target_layer
        return (
            position,
            (
                value,
                self._brush_radius(),
                self.tolerance,
                self.boundary,
                bool(target.preserve_labels),
                int(target.selected_label),
                self.plane,
                self._flat_axes(),
            ),
        )

    def _brush_region(
        self, position: tuple[int, ...], value: int, edge: float = 0.4
    ) -> tuple[tuple[slice, ...], np.ndarray, np.ndarray]:
        """The region grown from position within the brush.

        Painting takes the background and the label itself (with preserve labels),
        or any pixel. Erasing takes the selected label (with preserve labels), or any
        label. At a tolerance of 1, the brush takes all of its ball where free.

        Args:
            position (tuple[int, ...]): the position of the mouse.
            value (int): the value to paint (0: erase).
            edge (float): how far nuclei are grown down their edge (see
                region_growing.extend_down_edge).

        Returns:
            tuple of the box (in the edited image), the pixels that painting value
            there changes and the outline to show.
        """

        target = self.target_layer
        preserve = bool(target.preserve_labels)
        selected = int(target.selected_label)

        # the pixels of the label itself, and the pixels the brush may take
        def label_of(sl: tuple[slice, ...]) -> np.ndarray:
            labels = self._labels(sl)
            if value:
                return labels == value
            if preserve and selected:
                return labels == selected
            return labels != 0

        # determine which pixels are free to take (depending on whether we are erasing or
        # painting, whether preserve labegls is active, and what the to be painted value is,
        # and what the selected label is.)
        def free(sl: tuple[slice, ...]) -> np.ndarray:
            if value == 0:
                return label_of(sl)
            labels = self._labels(sl)
            return (labels == 0) | (labels == value)

        restricted = preserve or value == 0

        # grow in the plane of the brush without the flat axes (the axes not spanned by the brush, e.g. when painting in 2D)
        flat = self._flat_axes()
        ndim = self.image.ndim

        def lift(sl: tuple[slice, ...]) -> tuple[slice, ...]:
            """A box in the plane to a box in the edited image."""
            it = iter(sl)
            return tuple(
                slice(position[i], position[i] + 1) if i in flat else next(it)
                for i in range(ndim)
            )

        def plane_free(sl: tuple[slice, ...]) -> np.ndarray:
            return np.squeeze(free(lift(sl)), axis=flat)

        image = self.image[
            tuple(
                position[i] if i in flat else slice(None) for i in range(ndim)
            )
        ]
        spacing = np.delete(self._spacing(), flat)
        radius = self._brush_radius()
        center = tuple(c for i, c in enumerate(position) if i not in flat)
        if self.tolerance >= 1:  # napari's plain brush
            sl = stroke_box(center, radius, spacing, image.shape)
            grown = sphere_in(sl, center, radius, spacing)
            if restricted:
                grown &= plane_free(sl)
        else:
            sl, grown = grow_to_edges(
                image,
                center,
                radius,
                spacing,
                self.tolerance,
                free=plane_free if restricted else None,
                edge=edge,
                membranes=self.boundary == 'membranes',
            )
        ball = np.expand_dims(sphere_in(sl, center, radius, spacing), flat)
        sl, grown = lift(sl), np.expand_dims(grown, flat)

        # return the part that would change by the painting so that it can be previewed.
        label = label_of(sl)
        if restricted:
            ball &= free(sl)
        take = grown & ~label if value else grown
        if self.tolerance >= 1:
            change = take
        else:
            change = self._smooth_stroke(sl, take, label_of, value != 0, ball) # light smoothing
        outline = change | (grown & label) if value else change
        return sl, change, outline

    def _smooth_stroke(
        self,
        sl: tuple[slice, ...],
        take: np.ndarray,
        label_of: Callable[[tuple[slice, ...]], np.ndarray],
        grows: bool,
        reach: np.ndarray,
        sigma: float = 1.0,
    ) -> np.ndarray:
        """Lightly smooth the label where the brush changes it, so that it gets no
        thin protrusions or notches.

        Args:
            sl (tuple[slice, ...]): the box of the stroke.
            take (np.ndarray): the pixels the brush changes, in the box.
            label_of (Callable): gives the pixels of the label in a box.
            grows (bool): whether the brush paints (True) or erases.
            reach (np.ndarray): the pixels the smoothing may change (the ball of the
                brush).
            sigma (float): the sigma of the Gaussian, in pixels of the finest axis of
                the brush.

        Returns:
            np.ndarray: the smoothed change (take itself if nothing would be left).
        """

        if not take.any():
            return take
        flat = self._flat_axes()
        spacing = self._spacing()
        finest = np.delete(spacing, flat).min()
        sigma = min(sigma, self._brush_radius() / finest / 10)
        sigmas = [
            0.0 if i in flat else sigma * finest / s
            for i, s in enumerate(spacing)
        ]
        big, inner = pad_box(
            sl, np.ceil(3 * np.array(sigmas)), self.image.shape
        )
        label = label_of(big)
        after = label.copy()
        after[inner] = label[inner] | take if grows else label[inner] & ~take
        smooth = (
            ndi.gaussian_filter(
                after.astype(np.float32), sigmas, mode='nearest'
            )[inner]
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

    def _update_brush(self, force: bool = False) -> None:
        """Outline what a click with the paint brush or eraser would paint / erase at
        the mouse (computed again only when the position or the settings changed, or
        with force)."""

        position = self.last_position
        if not self._brush_tool() or position is None:
            self._hover = None
            if self.preview is not None:
                self._set_preview()
            return
        value = self._brush_value()
        key = self._brush_key(position, value)
        if not force and self._hover is not None and self._hover[0] == key:
            return
        sl, change, outline = self._brush_region(position, value)
        self._hover = (key, sl, change)
        if value:  # the color of the label (green if it has none)
            color = self.target_layer.get_color(value)
            self._set_color(
                [0.0, 1.0, 0.0, 1.0] if color is None else [*color[:3], 1.0]
            )
        else:
            self._set_color([1.0, 0.0, 0.0, 1.0])  # red
        self._set_preview(sl, outline)

    # painting

    def brush_draw(self, layer: Labels) -> Callable:
        """The paint function of a layer (or its copy in an orthogonal view): the
        snapped brush while it is in use, else napari's own."""

        def draw(
            new_label: int,
            last_cursor_coord: np.ndarray | None,
            coordinates: np.ndarray | None,
        ) -> None:
            if self.target_layer is None or self.active_tool(layer) not in (
                ERASE_TOOL,
                PAINT_TOOL,
            ):
                type(layer)._draw(
                    layer, new_label, last_cursor_coord, coordinates
                )
            elif coordinates is not None:
                self._paint(
                    layer, int(new_label), last_cursor_coord, coordinates
                )

        return draw

    def _paint(
        self,
        layer: Labels,
        value: int,
        last: list | None,
        coordinates: list,
    ) -> None:
        """Paint (erase with value 0) the region grown from the mouse, and along the way
        from the last mouse position. A pen only moves the outline (Control paints it)."""

        n = self.edit_ndim
        end = np.asarray(coordinates, dtype=float)[-n:]
        self._brush_layer = layer
        pen = self.pen
        if pen.confirm:  # a pen press with Control: paint the outline
            pressed = last is None or np.array_equal(last, coordinates)
            if pen.stylus and pressed:
                self._paint_outline(layer, value)
            return
        if pen.stylus:  # a pen: move the outline
            self.last_position = self._inside(end)
            self._pen_outline = True
            self._pen_layer = layer
            self._update_hover()
            return

        start = end if last is None else np.asarray(last, dtype=float)[-n:]
        spacing = self._spacing()
        step = max(
            self._brush_radius() / 2,
            float(np.delete(spacing, self._flat_axes()).max()),
        )
        distance = np.linalg.norm((end - start) * spacing)
        count = max(int(np.ceil(distance / step)), 1)
        painted = set()
        for t in np.arange(1, count + 1) / count:
            position = self._inside(start + t * (end - start))
            if position is None or position in painted:
                continue
            painted.add(position)
            hover = self._hover
            if hover is not None and hover[0] == self._brush_key(
                position, value
            ):
                sl, change = hover[1], hover[2]
            else:
                sl, change, _ = self._brush_region(position, value)
            self._hover = None
            self._set_pixels(layer, sl, change, value)
        self.last_position = self._inside(end)
        self._update_hover(force=True)

    def _confirm_pen_outline(self) -> None:
        """Control pressed: paint/erase the outline of the pen."""

        if self._pen_outline and self._brush_tool():
            self._paint_outline(
                self._pen_layer or self.target_layer, self._brush_value()
            )

    def _paint_outline(self, layer: Labels, value: int) -> None:
        """Paint/erase what the outline shows, and show it in all views
        right away."""

        self._update_hover()
        hover = self._hover
        if hover is None or hover[0][1][0] != value:
            return
        _, sl, change = hover
        if self._set_pixels(layer, sl, change, value):
            layer.events.data(value=layer.data) # trigger update so that ortho view sync
        self._update_hover(force=True)

    # settings

    def change_tolerance(self, looser: bool, step: float = 0.05) -> None:
        """, / .: stricter / more permissive region growing."""

        step = step if looser else -step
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
        """Set the boundaries in the image: 'nuclei' or 'membranes' (and update the
        outline)."""

        if boundary not in ('nuclei', 'membranes'):
            raise ValueError("boundary must be 'nuclei' or 'membranes'")
        self.boundary = boundary
        self._schedule_hover()
