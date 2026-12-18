"""Region growing from a point up to the edges (intensity gradients) of an intensity
image, used by the snapped paint brush and eraser (see brush.py)."""

from collections.abc import Callable

import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import watershed


def typical_radius(size: float, spacing: np.ndarray) -> float:
    """Radius (in world units) of a circle or sphere of size pixels."""

    volume = size * np.prod(spacing)
    if len(spacing) == 3:
        return float((3 * volume / (4 * np.pi)) ** (1 / 3))
    return float(np.sqrt(volume / np.pi))


def pad_box(
    sl: tuple[slice, ...], margins: float | np.ndarray, shape: tuple[int, ...]
) -> tuple[tuple[slice, ...], tuple[slice, ...]]:
    """A box (slices) with margins around it (within shape), and the slices of the
    original box within the padded one."""

    margins = np.broadcast_to(np.asarray(margins, dtype=int), len(sl))
    padded = tuple(
        slice(max(s.start - m, 0), min(s.stop + m, n))
        for s, m, n in zip(sl, margins, shape, strict=True)
    )
    inner = tuple(
        slice(s.start - p.start, s.stop - p.start)
        for s, p in zip(sl, padded, strict=True)
    )
    return padded, inner


def stroke_box(
    center: tuple[int, ...],
    radius: float,
    spacing: np.ndarray,
    shape: tuple[int, ...],
) -> tuple[slice, ...]:
    """Bounding box of a sphere (radius in world units) around center."""

    radii = radius / np.asarray(spacing, dtype=float)
    return tuple(
        slice(max(int(c - r) - 1, 0), min(int(c + r) + 2, n))
        for c, r, n in zip(center, radii, shape, strict=True)
    )


def sphere_in(
    sl: tuple[slice, ...],
    center: tuple[int, ...],
    radius: float,
    spacing: np.ndarray,
) -> np.ndarray:
    """The sphere of the given radius (world units) around center, in the box sl."""

    return (
        sum(
            ((g - c) * s / radius) ** 2
            for g, c, s in zip(np.ogrid[sl], center, spacing, strict=True)
        )
        <= 1
    )


def smooth_and_gradient(
    image: np.ndarray, sl: tuple[slice, ...], spacing: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The smoothed image (gaussian with sigma 1) in the box sl and its gradient magnitude (central differences, in intensity per
    pixel of the finest axis).

    Args:
        image (np.ndarray): the intensity image.
        sl (tuple[slice, ...]): the box to compute.
        spacing (np.ndarray): the pixel size per axis.

    Returns:
        tuple of the smoothed image and its gradient magnitude, in the box sl.
    """

    spacing = np.asarray(spacing, dtype=float)
    sigmas = spacing.min() / spacing
    # the Gaussian needs a margin of 4 sigmas, the differences one more pixel
    padded, inner = pad_box(
        sl, int(np.ceil(4 * sigmas.max())) + 1, image.shape
    )
    smooth = ndi.gaussian_filter(image[padded].astype(np.float32), sigmas)
    derivatives = np.gradient(smooth, *(spacing / spacing.min()))
    gradient = np.sqrt(sum(d * d for d in derivatives))
    return smooth[inner], gradient[inner]


def grow_to_edges(
    image: np.ndarray,
    center: tuple[int, ...],
    radius: float,
    spacing: np.ndarray,
    tolerance: float,
    free: Callable[[tuple[slice, ...]], np.ndarray] | None = None,
    edge: float = 0.0,
    membranes: bool = False,
    min_flat_fraction: float = 0.02,
) -> tuple[tuple[slice, ...], np.ndarray]:
    """Grow a region from the mouse position up to the edges in the image, within a
    sphere.

    The pixels in the sphere with the lowest gradient magnitude count as flat. The tolerance
    shifts this by setting the fraction of flat pixels. When the mouse is not on a flat pixel, the
    seed walks down the gradient to a local minimum first. The flat component of the
    seed gets value 1 and is flooded (watershed) against the other large flat components and the
    surface of the sphere, which get value 2. For nuclei (bright objects with a single edge) the
    gradient magnitude is flooded, and the region is then moved further down its
    edge via extend_down_edge. For membranes (dark-light-dark) the smoothed intensity is flooded instead, so that the region stops on the
    bright line.

    Args:
        image (np.ndarray): the intensity image (2D or 3D).
        center (tuple[int, ...]): the position of the mouse.
        radius (float): the radius of the sphere, in world units.
        spacing (np.ndarray): the pixel size per axis.
        tolerance (float): 0 - 1, the fraction of the pixels that count as flat.
        free (Callable, optional): gives the pixels of a box that the region may
            take (preserve labels), None: all.
        edge (float): how far to move the region down the edge of a nucleus (0: not
            at all, 1: down to the background level).
        membranes (bool): whether the boundaries are bright lines (membranes).
        min_flat_fraction (float): flat components smaller than this fraction of the
            sphere are noise.

    Returns:
        tuple of the box of the sphere and the region in it (empty if center is not
        free).
    """

    spacing = np.asarray(spacing, dtype=float)
    sl = stroke_box(center, radius, spacing, image.shape)
    sphere = sphere_in(sl, center, radius, spacing)
    allowed = sphere.copy()
    if free is not None:
        allowed &= free(sl)
    local_center = tuple(c - s.start for c, s in zip(center, sl, strict=True))
    if not allowed[local_center]:  # on a protected pixel (preserve labels)
        return sl, np.zeros(allowed.shape, dtype=bool)
    smooth, gradient = smooth_and_gradient(image, sl, spacing)
    flat = allowed & (gradient <= np.quantile(gradient[allowed], tolerance))

    # walk down the gradient from the mouse to a local minimum (the path joins the
    # flat pixels)
    path = [local_center]
    offsets = [
        np.array(o) - 1
        for o in np.ndindex(*(3,) * image.ndim)
        if any(i != 1 for i in o)
    ]
    for _ in range(int(radius / spacing.min()) + 1):
        best, lowest = None, gradient[path[-1]]
        for offset in offsets:
            pixel = tuple(
                int(c + o) for c, o in zip(path[-1], offset, strict=True)
            )
            if (
                all(
                    0 <= p < n
                    for p, n in zip(pixel, gradient.shape, strict=True)
                )
                and allowed[pixel]
                and gradient[pixel] < lowest
            ):
                best, lowest = pixel, gradient[pixel]
        if best is None:
            break
        path.append(best)
    for pixel in path:
        flat[pixel] = True

    # markers: 1 for the flat component of the seed, 2 for the other large flat
    # components (the background) and for the surface of the sphere
    structure = np.ones((3,) * image.ndim, dtype=bool)
    components, _ = ndi.label(flat, structure=structure)
    large = np.bincount(components.ravel()) >= min_flat_fraction * sphere.sum()
    large[0] = False
    markers = np.where(large[components], 2, 0).astype(np.int32)
    background = markers == 2
    surface = sphere & ~ndi.binary_erosion(sphere, structure, border_value=1)
    markers[allowed & surface] = 2
    own = np.isin(components, [components[pixel] for pixel in path])
    markers[own] = 1

    # flood the gradient (nuclei) or the smoothed intensity (membranes: the gradient
    # would have an edge on both sides of the bright line)
    landscape = smooth - smooth[allowed].min() if membranes else gradient
    landscape = np.where(own, 0, landscape).astype(np.float32, copy=False)
    footprint = ndi.generate_binary_structure(markers.ndim, 1)
    interior = (markers > 0) & (
        ndi.minimum_filter(markers, footprint=footprint, mode='nearest')
        == ndi.maximum_filter(markers, footprint=footprint, mode='nearest')
    )
    flooded = watershed(landscape, markers, mask=allowed & ~interior)
    flooded[interior] = markers[interior]
    region = flooded == 1

    if edge > 0 and not membranes:
        region = extend_down_edge(
            smooth, region, allowed & ~region & background, allowed, edge
        )
    return sl, region


def extend_down_edge(
    smooth: np.ndarray,
    region: np.ndarray,
    background: np.ndarray,
    allowed: np.ndarray,
    edge: float,
    margin: float = 0.2,
) -> np.ndarray:
    """
    For 'nuclei'-like edges only (bright to dark gradient). 
    Extend the given region down the outer side of its edge instead of being stuck on the middle. 
    'edge' indicates how far down to go: a value of 0 means not at all, a value of 1 means 
    all the way until the background level (flat) is reached. 
    Additional rules: 
        - The region only takes pixels that are allowed (preserve labels function).
        - The region only takes pixels that are continue the slope, without going back up.

    Args:
        smooth (np.ndarray): the smoothed image.
        region (np.ndarray): the region grown up to the middle of the edge.
        background (np.ndarray): the flat background around the region.
        allowed (np.ndarray): the pixels the region may take.
        edge (float): how far down the edge to go (0: not at all, 1: down to the
            background level).
        margin (float): the middle of the edge must lie at least this fraction of
            the contrast away from the inside and from the background (else it is no
            clear edge, and the region stays).

    Returns:
        np.ndarray: the extended region.
    """

    if edge <= 0 or not region.any() or not background.any():
        return region
    structure = np.ones((3,) * region.ndim, dtype=bool)
    outside = allowed & ~region
    ring = ndi.binary_dilation(region, structure) & outside
    if not ring.any():
        return region
    inside_level = float(np.median(smooth[region]))
    outside_level = float(np.median(smooth[background]))
    contrast = inside_level - outside_level
    if contrast == 0:
        return region
    fraction = (float(np.median(smooth[ring])) - outside_level) / contrast
    if not margin <= fraction <= 1 - margin:
        return region
    level = (smooth - outside_level) / contrast
    take = outside & (level >= (1 - min(edge, 1.0)) * fraction)

    # flood from the region over take, each pixel at most as high as the neighbor it
    # is reached from (on flat arrays padded by a pixel, only visiting the pixels
    # next to the ones taken)
    pad = [(1, 1)] * region.ndim
    grown = np.pad(region, pad).ravel()
    takeable = np.pad(take, pad).ravel()
    levels = np.pad(level, pad, constant_values=np.inf).ravel()
    shape = tuple(n + 2 for n in region.shape)
    strides = np.cumprod((1,) + shape[:0:-1])[::-1]
    offsets = np.array(
        [
            int(np.dot(np.array(o) - 1, strides))
            for o in np.ndindex(*(3,) * region.ndim)
            if any(i != 1 for i in o)
        ]
    )
    near = ndi.binary_dilation(take, structure)
    frontier = np.flatnonzero(np.pad(region & near, pad))
    while frontier.size:
        neighbors = (frontier[:, None] + offsets[None, :]).ravel()
        parents = np.repeat(levels[frontier], len(offsets))
        ok = (
            takeable[neighbors]
            & ~grown[neighbors]
            & (levels[neighbors] <= parents)
        )
        frontier = np.unique(neighbors[ok])
        grown[frontier] = True
    return grown.reshape(shape)[tuple(slice(1, -1) for _ in shape)]
