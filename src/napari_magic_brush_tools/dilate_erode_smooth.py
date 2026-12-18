"""The dilate / erode / smooth tool (Shift+4).

The selected label is outlined in green: [ erodes it by a pixel, ] dilates it by a
pixel, \\ smooths it (as much as the smoothness says). Enter applies the outline to
the label, Escape discards the changes. Clicking on a label selects it for editing.
The tool respects the 'n edit dims' and 'preserve labels' settings. The additional
'preserve interfaces' setting keeps all label-label interfaces intact, so that
erosion does not create gaps between labels. Changing a setting redoes the last step
with the new setting.

DilateErodeSmooth is mixed into editor.LabelEditor.
"""

from collections.abc import Callable

import numpy as np
from napari.utils.notifications import show_info
from scipy import ndimage as ndi
from scipy.signal import fftconvolve

from napari_magic_brush_tools.keybindings import MORPH_TOOL
from napari_magic_brush_tools.region_growing import pad_box, typical_radius


def _union(a: tuple[slice, ...], b: tuple[slice, ...]) -> tuple[slice, ...]:
    """The box around two boxes."""

    return tuple(
        slice(min(x.start, y.start), max(x.stop, y.stop))
        for x, y in zip(a, b, strict=True)
    )


def _crop(
    sl: tuple[slice, ...], mask: np.ndarray, box: tuple[slice, ...]
) -> np.ndarray:
    """A mask (in the box sl) in another box (False outside of sl)."""

    out = np.zeros([b.stop - b.start for b in box], dtype=bool)
    source, target = [], []
    for s, b in zip(sl, box, strict=True):
        lo, hi = max(s.start, b.start), min(s.stop, b.stop)
        if lo >= hi:
            return out
        source.append(slice(lo - s.start, hi - s.start))
        target.append(slice(lo - b.start, hi - b.start))
    out[tuple(target)] = mask[tuple(source)]
    return out


def _trim(
    sl: tuple[slice, ...], mask: np.ndarray
) -> tuple[tuple[slice, ...], np.ndarray] | None:
    """The box of the pixels of a mask (in the box sl) and the mask in it, None if
    it is empty."""

    if not mask.any():
        return None
    inner = []
    for axis in range(mask.ndim):
        others = tuple(i for i in range(mask.ndim) if i != axis)
        found = np.flatnonzero(mask.any(axis=others))
        inner.append(slice(int(found[0]), int(found[-1]) + 1))
    box = tuple(
        slice(s.start + i.start, s.start + i.stop)
        for s, i in zip(sl, inner, strict=True)
    )
    return box, mask[tuple(inner)]


def erode_dilate(
    region: np.ndarray,
    preserved: np.ndarray,
    interface: np.ndarray,
    count: int,
    ratios: np.ndarray,
    dilate: bool,
) -> np.ndarray:
    """Anisotropic dilation or erosion by one step.

    Args:
        region (np.ndarray): label region to erode/dilate
        preserved (np.ndarray): mask of the pixels of other labels that should be
            protected (preserve labels)
        interface (np.ndarray): mask of the pixels of other labels whose interface
            with the region should be kept (preserve interfaces). Where the region
            covers them, erosion gives them back.
        count (int): the number of the step. The steps are alternately along the
            axes only and also diagonally (about round).
        ratios (np.ndarray): the pixel size of the finest axis over that of each
            axis. With a lower resolution along an axis, that axis takes a step only
            every few steps (equal steps in world units).
        dilate (bool): dilate (True) or erode.

    Returns:
        np.ndarray of the eroded or dilated region
    """

    axes = [
        j
        for j, r in enumerate(ratios)
        if np.floor(count * r + 1e-9) > np.floor((count - 1) * r + 1e-9)
    ]
    structure = np.zeros((3,) * region.ndim, dtype=bool)
    if count % 2 == 0:  # diagonal
        index = [slice(None) if i in axes else 1 for i in range(region.ndim)]
        structure[tuple(index)] = True
    else:
        center = [1] * region.ndim
        structure[tuple(center)] = True
        for axis in axes:
            for offset in (0, 2):
                index = list(center)
                index[axis] = offset
                structure[tuple(index)] = True
    # dilation: dilate by structure, but exclude the preserved pixels from other
    # labels
    if dilate:
        return region | (ndi.binary_dilation(region, structure) & ~preserved)
    # erosion: identify background (excl interfaces) and dilate it, then subtract
    # that from region. The pixels the region took over from other labels (e.g.
    # by a dilation) go as well: they keep their own label, so that leaves no gap.
    side = ~ndi.binary_fill_holes(region | interface)
    taken = interface & ndi.binary_dilation(~region, structure)
    return region & ~ndi.binary_dilation(side, structure) & ~taken


def smooth_region(
    region: np.ndarray,
    preserved: np.ndarray,
    interface: np.ndarray,
    radii: np.ndarray,
) -> np.ndarray:
    """Smooth a region like a median filter. Pixels in a ball of mostly background
    will become background, pixels in a ball of mostly label pixels get the label
    value.

    Args:
        region (np.ndarray): region to smooth
        preserved (np.ndarray): mask of the pixels of other labels that should be
            protected (preserve labels)
        interface (np.ndarray): mask of the pixels of other labels that count as
            labeled (preserve interfaces)
        radii (np.ndarray): ball radii in pixels per axis (can be anisotropic)

    Returns:
        np.ndarray of the smoothed region
    """

    half = np.floor(radii).astype(int)
    grid = np.ogrid[tuple(slice(-h, h + 1) for h in half)]
    ball = (
        sum((g / r) ** 2 for g, r in zip(grid, radii, strict=True)) <= 1
    ).astype(np.float32)
    labeled = ndi.binary_fill_holes(region | interface)

    # fast fft convolution based calculation to get the number of pixels of the
    # ball around each pixel
    pad = [(h, h) for h in half]
    padded_labels = np.pad(labeled.astype(np.float32), pad, mode='edge')
    in_labels = np.rint(
        fftconvolve(padded_labels, ball, mode='valid')
    )  # pixels in the filled region
    padded_region = np.pad(region.astype(np.float32), pad, mode='edge')
    in_region = np.rint(
        fftconvolve(padded_region, ball, mode='valid')
    )  # pixels in the original region

    majority = ball.sum() / 2  # half the pixels in the ball
    # pixels are added if not in region, not in preserved, majority is in
    # in_labels, and at least half of the in_label pixels come from the region.
    grow = (
        ~region
        & ~preserved
        & (in_labels > majority)
        & (2 * in_region >= in_labels)
    )
    # pixel shrinks if it was part of region but majority around it is not
    shrink = region & (in_labels < majority)
    return (region | grow) & ~shrink


class DilateErodeSmooth:
    """The dilate / erode / smooth tool of a LabelEditor (mixed into it)."""

    def _init_morph(self) -> None:
        self.smoothness = 0.5  # (0 - 1)
        self.preserve_interfaces = True  # maintain existing interfaces
        self.on_smoothness_changed: Callable | None = None
        # the label of the tool and its outlines, see _start_morph
        self._morph = None

    def _morph_settings(self) -> tuple:
        """The settings a step depends on (preserve labels first)."""

        return (
            bool(self.target_layer.preserve_labels),
            self.preserve_interfaces,
            self.smoothness,
            self._flat_axes(),  # (n edit dims)
        )

    def _start_morph(self, label: int) -> None:
        """Start over on a label: outline it as it is."""

        box = self.label_box(label) if label else None
        self._morph = {
            'label': label,
            'plane': self.plane,
            'base': box,  # the outline at the start: Escape goes back to it
            'previous': box,  # the outline before the last step
            'current': box,
            'step': None,  # the last step: its kind (erode, dilate, smooth) and position
            'count': 0,  # the number of dilate / erode steps
            'settings': self._morph_settings(),
        }
        self._set_color([0.0, 1.0, 0.0, 1.0])
        self._set_preview(*(box or ()))

    def _update_morph(self, force: bool = False) -> None:
        """Outline the selected label (start over when it, or the plane, changed, or
        with force). When the settings changed, redo the last step from the
        previous outline."""

        label = int(self.target_layer.selected_label)
        morph = self._morph
        if (
            force
            or morph is None
            or (morph['label'], morph['plane']) != (label, self.plane)
        ):
            self._start_morph(label)
            return
        old, morph['settings'] = morph['settings'], self._morph_settings()
        if morph['step'] is None or morph['settings'] == old:
            return

        # preserve labels turned on: the previous outline loses the pixels of the
        # other labels (e.g. of earlier dilations)
        if (
            morph['settings'][0]
            and not old[0]
            and morph['previous'] is not None
        ):
            sl, region = morph['previous']
            labels = self._labels(sl)
            others = (labels != 0) & (labels != label)
            morph['previous'] = _trim(sl, region & ~others)

        morph['current'] = self._step(morph['previous'], *morph['step'])
        self._set_color([0.0, 1.0, 0.0, 1.0])
        self._set_preview(*(morph['current'] or ()))

    def morph(self, kind: str) -> None:
        """[ / ] / \\: erode / dilate / smooth the label of the tool (kind: 'erode',
        'dilate' or 'smooth')."""

        if self.active_tool() != MORPH_TOOL or self._morph is None:
            return
        self._update_morph()  # (if the settings changed just before)
        morph = self._morph
        if morph['current'] is None:
            show_info('Click on a label first.')
            return

        # the position of the step: the displayed plane of the layer under the mouse
        # (with 2D n edit dims, the step is in that plane only)
        layer = self._brush_layer or self.target_layer
        try:
            coords = layer._data_slice.point
        except AttributeError:
            coords = self.target_layer.world_to_data(self.viewer.dims.point)
        coords = np.nan_to_num(
            np.asarray(coords, dtype=float)
        )  # (NaN: displayed)
        position = tuple(
            int(np.clip(np.round(c), 0, s - 1))
            for c, s in zip(
                coords[-self.edit_ndim :], self.image.shape, strict=True
            )
        )

        if kind != 'smooth':
            morph['count'] += 1
        morph['step'] = (kind, position)
        morph['previous'] = morph['current']
        morph['current'] = self._step(morph['previous'], kind, position)
        if morph['current'] is morph['previous']:
            show_info(
                {
                    'erode': 'The label does not shrink further here.',
                    'dilate': 'The label does not grow further here.',
                    'smooth': 'The label is smooth already (a higher smoothness '
                    'smooths more).',
                }[kind]
            )
        self._set_color([0.0, 1.0, 0.0, 1.0])
        self._set_preview(*(morph['current'] or ()))

    def _step(
        self,
        outline: tuple[tuple[slice, ...], np.ndarray] | None,
        kind: str,
        position: tuple[int, ...],
    ) -> tuple[tuple[slice, ...], np.ndarray] | None:
        """An outline (box and mask, None: empty) after a step ('erode', 'dilate' or
        'smooth') with the current settings, in the plane of position along the flat
        axes. The same outline if the step changes nothing."""

        if outline is None:
            return outline
        sl, region = outline
        flat = self._flat_axes()
        if any(not sl[i].start <= position[i] < sl[i].stop for i in flat):
            return outline  # (not in the plane)
        ndim = region.ndim
        axes = [i for i in range(ndim) if i not in flat]
        spacing = self._spacing()[axes]
        ratios = spacing.min() / spacing

        margins = np.zeros(ndim)
        if kind == 'smooth':
            in_plane = tuple(
                position[i] - sl[i].start if i in flat else slice(None)
                for i in range(ndim)
            )
            size = max(int(np.count_nonzero(region[in_plane])), 1)
            radius = self.smoothness * 0.25 # maximum smoothness is a quarter of the label
            radius *= typical_radius(size, spacing) / spacing.min()
            radii = max(radius, 1.0) * ratios
            margins[axes] = np.floor(radii) + 1
        else:
            margins[axes] = 1
        big, _ = pad_box(sl, margins, self.image.shape)
        box = tuple(
            slice(position[i], position[i] + 1) if i in flat else big[i]
            for i in range(ndim)
        )

        # the other labels: protected (preserve labels) and kept as interfaces
        # (preserve interfaces)
        before = _crop(sl, region, box)
        labels = self._labels(box)
        others = (labels != 0) & (labels != self._morph['label'])
        none = np.zeros_like(others)
        preserved = others if self.target_layer.preserve_labels else none
        interface = others if self.preserve_interfaces else none
        inside, preserved, interface = (
            np.squeeze(a, axis=flat) for a in (before, preserved, interface)
        )
        if kind == 'smooth':
            after = smooth_region(inside, preserved, interface, radii)
        else:
            after = erode_dilate(
                inside,
                preserved,
                interface,
                self._morph['count'],
                ratios,
                kind == 'dilate',
            )
        after = np.expand_dims(after, flat)
        if np.array_equal(after, before):
            return outline

        # the new outline: the old one with the box of the step replaced
        union = _union(sl, box)
        full = _crop(sl, region, union)
        full[
            tuple(
                slice(b.start - u.start, b.stop - u.start)
                for b, u in zip(box, union, strict=True)
            )
        ] = after
        return _trim(union, full)

    def apply_morph(self) -> None:
        """Enter: write the outline of the tool into the layer (one undo step), and
        go on with the result."""

        morph = self._morph
        if (
            self.active_tool() != MORPH_TOOL
            or morph is None
            or morph['base'] is None
        ):
            return
        label = morph['label']
        base, current = morph['base'], morph['current']
        box = base[0] if current is None else _union(base[0], current[0])
        region = (
            np.zeros([s.stop - s.start for s in box], dtype=bool)
            if current is None
            else _crop(*current, box)
        )
        labels = self._labels(box)
        written = self._write(
            box, ~region & (labels == label), 0
        ) + self._write(box, region & (labels != label), label)

        # write paint events and add to history
        history = getattr(self.target_layer, '_undo_history', None)
        if written > 1 and history is not None and len(history) >= written:
            items = [history.pop() for _ in range(written)]
            history.append([atom for item in reversed(items) for atom in item])
        self._start_morph(label)

    def discard_morph(self) -> None:
        """Escape: discard the changes (start over on the label)."""

        morph = self._morph
        if self.active_tool() == MORPH_TOOL and morph is not None:
            self._start_morph(morph['label'])

    # settings

    def set_smoothness(self, smoothness: float) -> None:
        """Set how much \\ smooths (0 - 1; redoes the last step)."""

        self.smoothness = smoothness
        if self.on_smoothness_changed is not None:
            self.on_smoothness_changed(smoothness)
        self._schedule_hover()

    def change_smoothness(self, more: bool, step: float = 0.05) -> None:
        """, / .: less / more smoothing."""

        step = step if more else -step
        self.set_smoothness(
            round(float(np.clip(self.smoothness + step, 0, 1)), 4)
        )

    def set_preserve_interfaces(self, preserve: bool) -> None:
        """Whether eroding and smoothing keep the borders with other labels (redoes
        the last step)."""

        self.preserve_interfaces = bool(preserve)
        self._schedule_hover()
