"""The fragment tool for splitting and merging labels.

Usage:
The selected label is outlined in green. A click in a label selects it and places the first 
seed. A following Shift + click in another part of the same label previews the
split in two outlines (green and magenta). The cut follows the boundaries in the image and the narrowings of the label, and is
smoothed slightly via stiffen_cut. The split position can be adjusted by the slider. 
Enter applies the split, Escape discards it. Shift + click in another
label merges its fragment into the selected label. Respects the n edit dims setting.

Fragment is mixed into editor.LabelEditor.
"""

from collections.abc import Callable

import numpy as np
from napari.utils.notifications import show_info
from scipy import ndimage as ndi
from scipy.signal import fftconvolve
from skimage.graph import MCP_Geometric
from skimage.morphology import reconstruction

from napari_magic_brush_tools.keybindings import FRAGMENT_TOOL
from napari_magic_brush_tools.region_growing import (
    pad_box,
    smooth_and_gradient,
    typical_radius,
)


class Splitter:
    """Splits an object (a mask in the box sl) in two parts between two sets of seeds along the boundary in the image that stands out
    most from the object: a bright line (e.g. a membrane) or a dark one (e.g. the gap
    between touching nuclei), and through the narrowings of the object (e.g. the 'neck'
    in a snowman-shaped blob).

    Each pixel gets the cost of the cheapest path to either set of seeds, through an object
    where boundaries and narrowings are expensive to cross. The cut lies where both
    costs are equal. 

    Args:
        image (np.ndarray): the intensity image.
        sl (tuple[slice, ...]): the box of the object.
        mask (np.ndarray): the object, in the box.
        seeds_a (list[tuple[int, ...]]): the seeds of part a.
        seeds_b (list[tuple[int, ...]]): the seeds of part b.
        spacing (np.ndarray): the pixel size per axis.
        seed_size (float): the radius of the balls around the seeds, as a fraction
            of the distance between the seeds.
        boundary_cost (float): how much more expensive crossing a boundary (or a
            narrowing) is than a flat part of the object (higher: the cut sticks to
            boundaries more).
        tie (float): the weight of the plain distance to the seeds (where nothing
            else decides, the cut lies halfway).
        shape_weight (float): the weight of the narrowings of the object against the
            boundaries in the image.
        border_weight (float): the cost of the border of the object, against a
            narrowing (so that a cut does not slip around the end of a boundary).
        noise (float): boundaries must stand out from the noise by this many times
            its standard deviation.
        band (int): the pixels on either side of a cut that its boundary must stand
            out from.
    """

    def __init__(
        self,
        image: np.ndarray,
        sl: tuple[slice, ...],
        mask: np.ndarray,
        seeds_a: list[tuple[int, ...]],
        seeds_b: list[tuple[int, ...]],
        spacing: np.ndarray,
        seed_size: float = 0.35,
        boundary_cost: float = 40.0,
        tie: float = 1.0,
        shape_weight: float = 1.0,
        border_weight: float = 0.3,
        noise: float = 3.0,
        band: int = 3,
    ) -> None:
        spacing = np.asarray(spacing, dtype=float)
        self.mask = mask
        seeds = [
            [
                tuple(p - s.start for p, s in zip(seed, sl, strict=True))
                for seed in group
            ]
            for group in (seeds_a, seeds_b)
        ]

        # use the distance map to compute the thickness of the object
        inner = tuple(slice(1, -1) for _ in mask.shape)
        thickness = ndi.distance_transform_edt(
            np.pad(mask, 1), sampling=spacing
        )[inner]
        thickest = max(float(thickness.max()), 1e-9)
        margins = [max(1, round(thickest / s)) for s in spacing]
        window = tuple(2 * m + 1 for m in margins)
        # compute local narrowing
        outside = tuple(slice(m, -m) for m in margins)
        narrowing = (
            ndi.grey_closing(
                np.pad(thickness, [(m, m) for m in margins]), size=window
            )[outside]
            - thickness
        )
        # combine two costs: narrowing favors local necks, thicknest-thickness adds a border cost to make pixels near the boundary more expensive to cut. 
        shape = (narrowing + border_weight * (thickest - thickness)) / thickest

        # the distance to each set of seeds, and the balls around them
        distances = []
        for group in seeds:
            points = np.ones(mask.shape, dtype=bool)
            for seed in group:
                points[seed] = False
            distances.append(
                ndi.distance_transform_edt(points, sampling=spacing)
            )
        separation = min(
            float(np.linalg.norm(np.subtract(a, b) * spacing))
            for a in seeds[0]
            for b in seeds[1]
        )
        balls = []
        for group, distance in zip(seeds, distances, strict=True):
            radius = max(
                min(
                    seed_size * separation,
                    0.5 * max(thickness[seed] for seed in group),
                ),
                float(spacing.max()),
            )
            ball = mask & (distance <= radius)
            if (
                not ball.any()
            ):  # a seed outside of the object: its nearest part
                ball = mask & (distance <= distance[mask].min())
            balls.append(ball)
        balls[0] &= ~balls[1]

        # the noise of the image in the object 
        padded, inner = pad_box(sl, margins, image.shape)
        smooth_padded, _ = smooth_and_gradient(image, padded, spacing)
        smooth = smooth_padded[inner]
        residual = (np.asarray(image[sl], dtype=float) - smooth)[mask]
        noise_level = 1.4826 * np.median(
            np.abs(residual - np.median(residual))
        )

        # try a cut along a bright line and along a dark line, and keep the one
        # that stands out more from its sides
        footprint = ndi.generate_binary_structure(mask.ndim, 1)
        best_score = -np.inf
        self.difference = None
        for sign in (1, -1):
            if sign > 0:
                line = smooth_padded - ndi.grey_opening(
                    smooth_padded, size=window, mode='nearest'
                )
            else:
                line = (
                    ndi.grey_closing(smooth_padded, size=window, mode='nearest')
                    - smooth_padded
                )
            line = line[inner]
            high = np.percentile(line[mask], 99)
            ridge = np.clip(
                line / max(high, noise * noise_level, 1e-9), 0, 1
            )
            cost = np.where(
                mask,
                1 + boundary_cost * (ridge + shape_weight * shape),
                np.inf,
            )
            costs = []
            for ball in balls:
                paths = MCP_Geometric(cost, sampling=tuple(spacing))
                costs.append(
                    paths.find_costs(
                        list(zip(*np.nonzero(ball), strict=True))
                    )[0]
                )
            with np.errstate(invalid='ignore'):
                difference = costs[0] - costs[1]
                difference += tie * (distances[0] - distances[1])
            # pixels that are not connected to the seeds go to the nearest seed
            unreached = mask & np.isnan(difference)
            difference[unreached] = np.where(
                distances[0] <= distances[1], -np.inf, np.inf
            )[unreached]
            # the score of the cut: its boundary against the pixels near it
            a = mask & (difference < 0)
            b = mask & ~a
            cut = (a & ndi.binary_dilation(b, footprint)) | (
                b & ndi.binary_dilation(a, footprint)
            )
            if not cut.any():
                score = -np.inf
            else:
                near = ndi.binary_dilation(cut, iterations=band) & mask & ~cut
                score = ridge[cut].mean() - (
                    ridge[near].mean() if near.any() else 0
                )
            if self.difference is None or score > best_score:
                self.difference, best_score = difference, score
                cost_a = costs[0]

        start = np.zeros(mask.shape, dtype=bool)
        for seed in seeds[0]:
            start[seed] = mask[seed]
        if not start.any():  
            start = balls[0]
        finite = np.isfinite(self.difference) & mask
        top = (
            float(np.abs(self.difference[finite]).max()) + 1
            if finite.any()
            else 1
        )
        difference = np.clip(np.where(mask, self.difference, top), -top, top)
        joins = reconstruction(
            np.where(start, difference, top), difference, method='erosion'
        )
        # the rank of each pixel of the object in the order in which it joins (with
        # the same difference: the one nearer to a first)
        order = np.lexsort((cost_a[mask], joins[mask]))
        self._rank = np.empty(order.size, dtype=np.int64)
        self._rank[order] = np.arange(order.size)
        self._joins = joins
        self._start = start
        # the share of part a (by size) at the cut where both costs are equal
        self.neutral = float(np.mean(joins[mask] < 0))

    def split(
        self, fraction: float | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """The masks of part a and part b (in the box): at the cut where both costs
        are equal, or with about fraction (0 - 1) of the pixels in part a (at least
        one pixel in each part)."""

        if fraction is None:
            a = self.mask & (self._joins < 0)
        else:
            n = self._rank.size
            count = int(np.clip(round(fraction * n), 1, max(n - 1, 1)))
            a = np.zeros(self.mask.shape, dtype=bool)
            a[self.mask] = self._rank < count
            # keep part a in one piece with its seeds
            pieces, _ = ndi.label(
                a, structure=np.ones((3,) * a.ndim, dtype=bool)
            )
            a &= np.isin(pieces, np.unique(pieces[self._start & a]))
        return a, self.mask & ~a


def stiffen_cut(
    part_a: np.ndarray,
    part_b: np.ndarray,
    radii: np.ndarray,
    seed_a: tuple[int, ...] | None,
    seed_b: tuple[int, ...] | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Smooth the cut between two parts of a label, so that bumps and notches of the
    cut smaller than a ball go (the parts get rounder).

    Each pixel of the label goes to the part that has most pixels in the ball around
    it.

    Args:
        part_a (np.ndarray): the first part.
        part_b (np.ndarray): the second part.
        radii (np.ndarray): the radii of the ball, in pixels per axis.
        seed_a (tuple[int, ...] | None): a pixel that stays in part a (None: none).
        seed_b (tuple[int, ...] | None): a pixel that stays in part b, which stays
            connected to it (None: none).

    Returns:
        tuple of the smoothed parts (the original ones if smoothing removes one).
    """

    half = np.floor(radii).astype(int)
    if not half.any():
        return part_a, part_b
    grid = np.ogrid[tuple(slice(-h, h + 1) for h in half)]
    ball = (
        sum((g / r) ** 2 for g, r in zip(grid, radii, strict=True)) <= 1
    ).astype(np.float32)
    pad = [(h, h) for h in half]
    in_a = np.rint(
        fftconvolve(np.pad(part_a.astype(np.float32), pad), ball, mode='valid')
    )
    in_b = np.rint(
        fftconvolve(np.pad(part_b.astype(np.float32), pad), ball, mode='valid')
    )
    label = part_a | part_b
    b = label & ((part_b & (in_b >= in_a)) | (in_b > in_a))
    if seed_a is not None:
        b[seed_a] = False
    if seed_b is not None:
        b[seed_b] = True
        components, _ = ndi.label(b, structure=np.ones((3,) * b.ndim))
        b = components == components[seed_b]
    if not b.any() or b.all() or not (label & ~b).any():
        return part_a, part_b
    return label & ~b, b


class Fragment:
    """The fragment tool of a LabelEditor (mixed into it)."""

    def _init_fragment(self) -> None:
        # (position, label) of the last plain click: the first seed of a split
        self.last_click = None
        # the outlined label: (label, plane, n edit dims), see _update_fragment
        self._fragment_shown = None
        # the previewed split: the label, its box and mask (without the flat axes),
        # its splitter, and its parts at the split position
        self._split = None
        # the share of the green part (by size) of the previewed split
        self.split_position = 0.5
        # called when a split is previewed, changes or ends
        self.on_split_changed: Callable | None = None

    def splitting(self) -> bool:
        """Whether a split is previewed."""

        return self._split is not None

    def _set_split(self, split: dict | None) -> None:
        """Preview a split (None: none). Enter and Escape are bound while there is
        one."""

        had = self._split is not None
        self._split = split
        self._fragment_shown = None
        if had != (split is not None):
            self._update_keys()
        if self.on_split_changed is not None and (had or split is not None):
            self.on_split_changed()

    def _split_parts(
        self, split: dict, fraction: float | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """The parts (green, the other) of a split at the split position (or with
        fraction of the pixels in part a). They are computed again only when the
        position changed."""

        if fraction is None:
            share = self.split_position
            fraction = share if split['green_a'] else 1 - share
        if split['fraction'] != fraction:
            spacing = self._spacing()[split['axes']]
            radius = 0.25 * typical_radius(int(split['mask'].sum()), spacing)
            split['parts'] = stiffen_cut(
                *split['splitter'].split(fraction),
                radius / spacing,
                *split['seeds'],
            )
            split['fraction'] = fraction
        a, b = split['parts']
        return (a, b) if split['green_a'] else (b, a)

    def _update_fragment(self, force: bool = False) -> None:
        """Outline the selected label in green, or the previewed split (discarded
        when the label, the plane or n edit dims changed, or with force)."""

        target = self.target_layer
        label = int(target.selected_label)
        key = (label, self.plane, target.n_edit_dimensions)
        if self._split is not None and (force or self._split['key'] != key):
            self._set_split(None)

        # the previewed split: green, and magenta (new label) or red (deleted)
        split = self._split
        if split is not None:
            keep, cut = self._split_parts(split)
            second = (
                [1.0, 0.0, 0.0, 1.0]
                if split['delete']
                else [1.0, 0.0, 1.0, 1.0]
            )
            self._set_color([0.0, 1.0, 0.0, 1.0], second)
            self._set_preview(
                split['sl'],
                np.expand_dims(keep, split['flat']),
                np.expand_dims(cut, split['flat']),
            )
            return

        # the selected label
        if not force and self._fragment_shown == key:
            return
        self._fragment_shown = key
        box = self.label_box(label) if label else None
        self._set_color([0.0, 1.0, 0.0, 1.0])
        self._set_preview(*(box or ()))

    def preview_split(
        self,
        label: int,
        a: tuple[int, ...],
        b: tuple[int, ...],
        delete: bool = False,
    ) -> bool:
        """Preview the split of a label in two between a and b (Enter applies it,
        see apply_split). The larger part keeps the label (green), the other part
        gets a new label; with delete, the part of b is deleted instead. With 2D n
        edit dims, the split is in the plane of b only (a is moved into that plane).
        Returns whether there is a split."""

        flat = self._flat_axes()
        a = tuple(b[i] if i in flat else p for i, p in enumerate(a))
        box = self.label_box(label, flat, b)
        if box is None or a == b:
            return False
        sl, mask = box

        # split in the plane: without the flat axes
        axes = [i for i in range(len(sl)) if i not in flat]
        image = self.image[
            tuple(b[i] if i in flat else slice(None) for i in range(len(sl)))
        ]
        mask = np.squeeze(mask, axis=flat)
        seeds = [tuple(p[i] for i in axes) for p in (a, b)]
        plane_sl = tuple(sl[i] for i in axes)
        splitter = Splitter(
            image,
            plane_sl,
            mask,
            [seeds[0]],
            [seeds[1]],
            self._spacing()[axes],
        )
        # the seeds in the box (None if not in the label), to keep them in their
        # part when the cut is smoothed
        local = []
        for seed in seeds:
            index = tuple(
                p - s.start for p, s in zip(seed, plane_sl, strict=True)
            )
            inside = all(
                0 <= i < n for i, n in zip(index, mask.shape, strict=True)
            )
            local.append(index if inside and mask[index] else None)

        split = {
            'key': (label, self.plane, self.target_layer.n_edit_dimensions),
            'label': label,
            'sl': sl,
            'mask': mask,
            'flat': flat,
            'axes': axes,
            'seeds': local,
            'splitter': splitter,
            'delete': delete,
            'green_a': True,
            'fraction': None,
        }
        # the larger part keeps the label (green), unless the other part is deleted
        neutral = splitter.neutral
        if not delete:
            a, b = self._split_parts(split, neutral)
            split['green_a'] = bool(a.sum() >= b.sum())
        self.split_position = neutral if split['green_a'] else 1 - neutral
        self._set_split(split)
        self._update_fragment()
        return True

    def apply_split(self) -> None:
        """Enter: apply the previewed split (one undo step). The label keeps the part
        in the green outline."""

        split = self._split
        if self.active_tool() != FRAGMENT_TOOL or split is None:
            return
        _, cut = self._split_parts(split)
        self._set_split(None)
        self.last_click = None
        label = split['label']
        value = 0 if split['delete'] else self.new_label_value()
        sl = split['sl']
        cut = np.expand_dims(cut, split['flat']) & (self._labels(sl) == label)
        self._write(sl, cut, value)
        self.target_layer.selected_label = (
            label  # (new_label_value changes it)
        )
        self._update_hover(force=True)

    def discard_split(self) -> None:
        """Escape: discard the previewed split."""

        if self._split is not None:
            self._set_split(None)
            self._update_hover(force=True)

    def set_split_position(self, share: float) -> None:
        """Move the cut of the previewed split: the share of the green part (0 - 1,
        by size)."""

        if self._split is None:
            return
        self.split_position = float(np.clip(share, 0, 1))
        if self.on_split_changed is not None:
            self.on_split_changed()
        self._schedule_hover()

    def change_split_position(self, larger: bool, step: float = 0.02) -> None:
        """, / .: a smaller / larger green part of the previewed split."""

        self.set_split_position(
            self.split_position + (step if larger else -step)
        )

    def merge_fragment(self, label: int, position: tuple[int, ...]) -> bool:
        """Merge the fragment of another label at position (its connected part; with
        2D n edit dims, in the plane of position) into label. Returns whether it
        did."""

        value = self._label_at(position)
        if value in (0, label):
            return False
        sl, mask = self.label_box(value, self._flat_axes(), position)
        components, _ = ndi.label(
            mask, structure=np.ones((3,) * mask.ndim, dtype=bool)
        )
        local = tuple(p - s.start for p, s in zip(position, sl, strict=True))
        return self._write(sl, components == components[local], label)

    def fragment_click(
        self,
        position: tuple[int, ...] | None,
        value: int,
        shift: bool,
        right: bool,
    ) -> None:
        """A click with the fragment tool (see on_mouse_drag). A plain click selects
        the clicked label (the first seed of a split). Shift + click in the same
        label previews a split between the two clicks (Shift + right click: the
        second part is deleted), in another label it merges the fragment under the
        mouse into the first label."""

        target = self.target_layer
        if not shift:
            self._set_split(None)
            target.selected_label = value
            self.last_click = (position, value)
            self._update_hover(force=True)
            return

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
        elif first[1] == value:
            self.preview_split(value, first[0], position, delete=right)
        elif right:
            show_info(
                'Shift + right click deletes a part of the label clicked before: '
                'click in it first.'
            )
        else:
            self._set_split(None)
            self.merge_fragment(first[1], position)
            self._update_hover(force=True)

        # the label of the first click (which keeps its part, or into which the
        # other label merged) stays selected
        if first is not None and first[1]:
            target.selected_label = first[1]
