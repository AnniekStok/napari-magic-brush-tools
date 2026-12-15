"""Region growing functions to grow from a point up to the edges (intensity gradients) of an
intensity image, and to split objects along bright (e.g. membranes) or dark (e.g. gaps between nuclei) boundaries. 
"""

from collections.abc import Callable

import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import watershed

MIN_FLAT_FRACTION = 0.02 # noise suppression
EDGE_STEP_MARGIN = 0.2 # to determine where to put the edge between a bright nucleus and the background. The halfway level of the edge must at least be this fraction of the contrast away from the inside. At values close to 1, the boundary is drawn on the inside of the edge, for low values, on the outside. 
SPLIT_SEED = 0.35 # initial seeds of a split, relative to the distance between the two clicks
MAX_PIXELS = 2_000_000 # cap the max number of pixels otherwise the plugin gets too slow

Mask = Callable[[tuple[slice, ...]], np.ndarray]


def typical_radius(size: float, spacing) -> float:
    """Radius (in world units) of a circle or sphere of size pixels."""

    volume = size * np.prod(spacing)
    if len(spacing) == 3:
        return float((3 * volume / (4 * np.pi)) ** (1 / 3))
    return float(np.sqrt(volume / np.pi))


def pad_box(sl: tuple[slice, ...], margins, shape) -> tuple:
    """The box slices with margins within shape, and the box slices within it."""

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


def smooth_crop(
    image: np.ndarray, sl: tuple[slice, ...], sigma: float, spacing
) -> np.ndarray:
    """Smoothed image in the crop slices, smoothing with a margin to avoid edge effects.
    sigma is given in pixels of the finest axis."""

    spacing = np.asarray(spacing, dtype=float)
    sigmas = sigma * spacing.min() / spacing
    # (the margin of the Gaussian's kernel: 4 sigmas)
    padded, inner = pad_box(sl, int(np.ceil(4 * sigmas.max())), image.shape)
    smooth = ndi.gaussian_filter(image[padded].astype(np.float32), sigmas)
    return smooth[inner]


def stroke_box(
    center: tuple[int, ...], radius: float, spacing, shape
) -> tuple[slice, ...]:
    """Bounding box of a sphere (radius in world units) around center: all pixels
    that grow_to_edges may return (at most)."""

    radii = radius / np.asarray(spacing, dtype=float)
    return tuple(
        slice(max(int(c - r) - 1, 0), min(int(c + r) + 2, n))
        for c, r, n in zip(center, radii, shape, strict=True)
    )


def smooth_and_gradient(
    image: np.ndarray, sl: tuple[slice, ...], spacing
) -> tuple[np.ndarray, np.ndarray]:
    """The smoothed image (sigma: 1 pixel of the finest axis) in the crop slices,
    and its gradient magnitude (in intensity per pixel of the finest axis): the
    central differences of the smoothed image (much faster than derivatives of
    Gaussians, and the smoothing is needed anyway)."""

    spacing = np.asarray(spacing, dtype=float)
    padded, inner = pad_box(sl, 1, image.shape)  # (for the differences)
    smooth = smooth_crop(image, padded, 1.0, spacing)
    derivatives = np.gradient(smooth, *(spacing / spacing.min()))
    gradient = np.sqrt(sum(d * d for d in derivatives))
    return smooth[inner], gradient[inner]


def sphere_in(
    sl: tuple[slice, ...], center, radius: float, spacing
) -> np.ndarray:
    """The sphere of the given radius (world units) around center, in the box slices."""

    return (
        sum(
            ((g - c) * s / radius) ** 2
            for g, c, s in zip(np.ogrid[sl], center, spacing, strict=True)
        )
        <= 1
    )


def grow_to_edges(
    image: np.ndarray,
    center: tuple[int, ...],
    radius: float,
    spacing: list[float] | np.ndarray,
    tolerance: float,
    free: Mask | None = None,
    edge: float = 0.0,
    membranes: bool = False,
) -> tuple[tuple[slice, ...], np.ndarray]:
    """Region growing from cursor location up to the edges of the image, bright or dark.

    Within the sphere of the given radius (world units), restricted to the pixels
    where free(sl) is True (preserve labels function), the fraction tolerance (0 to 1) of the pixels with the
    lowest gradient magnitude count as flat. When the tolerance is 1, all pixels in the 
    sphere count as flat. 
    
    If the cursor location (center) is not flat, a local minimum seed is determined by walking down the gradient
    along the steepest path. Otherwise, the seed is the same as the cursor location. 
    The seed region gets value 1, everything else big enough or part of the surface gets value 2. 
    The region with value 1 after watershedding is kept. 
  
    Different behavior depending on whether there are single edges (nuclei) or double edges (membranes). 
    The region floods the gradient magnitude for single edges and moves them further out by 'edge', 
    while for double edges the smoothed intensity is flooded instead of the gradient, so that it stops 
    at the bright boundary insteadl 

    Returns the bounding box of the sphere and the region within it (empty if center
    is not free).
    """

    spacing = np.asarray(spacing, dtype=float)
    sl = stroke_box(center, radius, spacing, image.shape)
    sphere = sphere_in(sl, center, radius, spacing)
    allowed = sphere.copy()
    if free is not None:
        allowed &= free(sl)
    local_center = tuple(c - s.start for c, s in zip(center, sl, strict=True))
    if not allowed[local_center]: # check if the cursor is not on a protected (preserve labels) pixel.
        return sl, np.zeros(allowed.shape, dtype=bool)
    smooth, gradient = smooth_and_gradient(image, sl, spacing)

    tolerance = float(np.quantile(gradient[allowed], tolerance))
    
    structure = np.ones((3,) * image.ndim, dtype=bool)
    flat = allowed & (gradient <= tolerance) # everything considered flat
    
    # if local center is not flat, descend to local minimum
    path = _descend(
        gradient, local_center, allowed, int(radius / spacing.min()) + 1
    )
    for pixel in path:
        flat[pixel] = True # add path to flat pixels

    # connected components labeling
    components, _ = ndi.label(flat, structure=structure)
    # get rid of small noise
    large = np.bincount(components.ravel()) >= MIN_FLAT_FRACTION * sphere.sum() 
    large[0] = False # component label 0 is excluded (bg)
    # everything large enough gets value 2
    markers = np.where(large[components], 2, 0).astype(np.int32) 
    # the surface of the sphere (all outer pixels)
    surface = sphere & ~ndi.binary_erosion(sphere, structure, border_value=1) 
    background = markers == 2  # all flat pixels
    markers[allowed & surface] = 2 # allowed surface pixels get value 2
    # pixels of the seed component get value 1
    own = np.isin(components, [components[pixel] for pixel in path])
    markers[own] = 1
    # Create a (smoothed) landscape for watershed. Membranes flood on the smoothed intensity because the gradients would have double boundaries. Edges flow on the gradient.  
    landscape = (
        smooth - smooth[allowed].min()  # (>= 0 where allowed)
        if membranes
        else gradient
    )
    # flood from the start
    flood = np.where(own, 0, landscape).astype(np.float32, copy=False)
    region = _watershed(flood, markers, allowed) == 1 # keep region 1
    
    # nuclei edges only: extend the edge slightly further out, but only if down the slope.
    if edge > 0 and not membranes:
        region = extend_down_edge(
            smooth,
            region,
            allowed & ~region & background,
            allowed,
            edge,
        )
    return sl, region


def _descend(
    gradient: np.ndarray,
    start: tuple[int, ...],
    allowed: np.ndarray,
    steps: int,
) -> list[tuple[int, ...]]:
    """The path of steepest descent of the gradient from start to a local minimum."""

    path = [start]
    shape = gradient.shape
    offsets = [
        np.array(o) - 1
        for o in np.ndindex(*(3,) * gradient.ndim)
        if any(i != 1 for i in o)
    ]
    for _ in range(steps):
        current = path[-1]
        best, lowest = None, gradient[current]
        for offset in offsets:
            pixel = tuple(
                int(c + o) for c, o in zip(current, offset, strict=True)
            )
            # assess every neighbor pixel: only take it if it is allowed, within the image, and lower than the current pixel
            if (
                all(0 <= p < n for p, n in zip(pixel, shape, strict=True))
                and allowed[pixel]
                and gradient[pixel] < lowest
            ):
                best, lowest = pixel, gradient[pixel]
        if best is None:
            break
        path.append(best)
    return path


def extend_down_edge(
    smooth: np.ndarray,
    region: np.ndarray,
    background: np.ndarray,
    allowed: np.ndarray,
    edge: float,
) -> np.ndarray:
    """
    For 'nuclei'-like edges only (bright to dark gradient). 
    Extend the given region down the outer side of its edge instead of being stuck on the middle. 
     'edge' indicates how far down to go: a value of 0 means not at all, a value of 1 means 
     all the way until the background level (flat) is reached. 
     Additional rules: 
        - The region only takes pixels that are allowed (preserve labels function).
        - The region only takes pixels that are continue the slope, without going back up.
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
    half_way = float(np.median(smooth[ring])) # median of the ring
    contrast = inside_level - outside_level
    if contrast == 0:
        return region
    fraction = (half_way - outside_level) / contrast
    if not EDGE_STEP_MARGIN <= fraction <= 1 - EDGE_STEP_MARGIN:
        return region
    # (in units of the contrast: the inside is high, the outside low)
    level = (smooth - outside_level) / contrast
    take = outside & (level >= (1 - min(edge, 1.0)) * fraction)
    return _flood_down(region, take, level)


def _flood_down(
    region: np.ndarray, take: np.ndarray, level: np.ndarray
) -> np.ndarray:
    """The region and the pixels of take that it reaches without going up in level
    (each one is at most as high as a neighbor that it is reached from). Only
    visits the pixels next to those taken (a flood, not filters of the box)."""

    pad = [(1, 1)] * region.ndim
    grown = np.pad(region, pad).ravel()
    allowed = np.pad(take, pad).ravel()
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
    # (the pixels of the region next to take)
    near = ndi.binary_dilation(take, np.ones((3,) * region.ndim, dtype=bool))
    frontier = np.flatnonzero(np.pad(region & near, pad))
    while frontier.size:
        neighbors = (frontier[:, None] + offsets[None, :]).ravel()
        parents = np.repeat(levels[frontier], len(offsets))
        ok = (
            allowed[neighbors]
            & ~grown[neighbors]
            & (levels[neighbors] <= parents)
        )
        frontier = np.unique(neighbors[ok])
        grown[frontier] = True
    inner = tuple(slice(1, -1) for _ in shape)
    return grown.reshape(shape)[inner]


def _watershed(
    gradient: np.ndarray, markers: np.ndarray, mask: np.ndarray
) -> np.ndarray:
    """Marker watershed, the same as skimage's, but faster for large markers: the
    pixels inside a marker (with the same marker all around) cannot change the
    flooding, so only the boundaries of the markers take part in it."""

    footprint = ndi.generate_binary_structure(markers.ndim, 1)
    interior = (markers > 0) & (
        ndi.minimum_filter(markers, footprint=footprint, mode='nearest')
        == ndi.maximum_filter(markers, footprint=footprint, mode='nearest')
    )
    labels = watershed(gradient, markers, mask=mask & ~interior)
    labels[interior] = markers[interior]
    return labels


def split_object(
    image: np.ndarray,
    sl: tuple[slice, ...],
    mask: np.ndarray,
    seeds_a: list[tuple[int, ...]],
    seeds_b: list[tuple[int, ...]],
    spacing,
) -> tuple[np.ndarray, np.ndarray]:
    """Split an object (mask in the bounding box sl) in two parts along the
    boundary between two sets of seed positions (in full image coordinates): a
    bright line (e.g. membranes) or a dark one (e.g. the gap between touching
    nuclei), whichever stands out more from the object.

    The seeds are taken as rough centers of the two parts: both start as equally
    large balls around them (SPLIT_SEED times the distance between the closest seeds
    of the two sets, divided halfway between them), before the watershed snaps the
    split to the boundary.

    Returns the masks of part a and part b, within sl.
    """

    spacing = np.asarray(spacing, dtype=float)

    def distance_to(seeds):
        points = np.ones(mask.shape, dtype=bool)
        for seed in seeds:
            points[
                tuple(p - s.start for p, s in zip(seed, sl, strict=True))
            ] = False
        return ndi.distance_transform_edt(points, sampling=spacing)

    dist_a, dist_b = distance_to(seeds_a), distance_to(seeds_b)
    separation = min(
        float(np.linalg.norm((np.subtract(a, b)) * spacing))
        for a in seeds_a
        for b in seeds_b
    )
    radius = max(SPLIT_SEED * separation, float(spacing.max()))

    markers = np.zeros(mask.shape, dtype=np.int32)
    markers[mask & (dist_a <= radius) & (dist_a < dist_b)] = 1
    markers[mask & (dist_b <= radius) & (dist_b < dist_a)] = 2
    for label, seeds in ((1, seeds_a), (2, seeds_b)):
        for seed in seeds:
            local = tuple(p - s.start for p, s in zip(seed, sl, strict=True))
            if mask[local]:
                markers[local] = label
    # the parts meet along a bright line (membranes) or a dark one (the gap between
    # touching nuclei): split along both, and keep the cut with more contrast
    smooth = smooth_crop(image, sl, 1.0, spacing)
    level = smooth[mask].mean()
    best, best_contrast = None, -np.inf
    for sign in (1, -1):  # (a bright line, a dark line)
        parts = watershed(sign * smooth, markers, mask=mask)
        cut = _interface(parts)
        if not cut.any():
            continue
        contrast = sign * (smooth[cut].mean() - level)
        if contrast > best_contrast:
            best, best_contrast = parts, contrast
    if best is None:
        best = parts
    return best == 1, best == 2


def _interface(parts: np.ndarray) -> np.ndarray:
    """The pixels of part 1 and 2 that touch the other part."""

    footprint = ndi.generate_binary_structure(parts.ndim, 1)
    return ((parts == 1) & ndi.binary_dilation(parts == 2, footprint)) | (
        (parts == 2) & ndi.binary_dilation(parts == 1, footprint)
    )
