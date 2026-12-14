"""Label editing operations. Every operation returns an undo record (see core.undo)."""
from __future__ import annotations

import numpy as np

# view planes: which array axis is the slice axis
AXIAL, CORONAL, SAGITTAL = "axial", "coronal", "sagittal"
PLANE_AXIS = {AXIAL: 0, CORONAL: 1, SAGITTAL: 2}


def _box(center, radii, shape):
    return tuple(slice(max(0, int(np.floor(c - r))), min(n, int(np.ceil(c + r)) + 1)) for c, r, n in zip(center, radii, shape))


def brush(layer: np.ndarray, center_zyx, radius_mm: float, spacing_zyx, value: int, plane: str = AXIAL, sphere: bool = False,
          constraint: tuple | None = None, only_label: int | None = None):
    """Paint ``value`` (0 = erase) in a disk on the current slice, or a sphere.

    constraint = (image_array, low, high): only voxels whose intensity lies in [low, high] change.
    only_label: when erasing, only voxels with this label are cleared (None = any label).
    Returns (bbox, old_patch) or None when nothing changed.
    """
    sp = np.asarray(spacing_zyx, float)
    radii = np.maximum(radius_mm / sp, 0.5)
    ax = PLANE_AXIS[plane]
    if not sphere:
        radii[ax] = 0
    bb = _box(center_zyx, radii, layer.shape)
    grids = np.meshgrid(*[np.arange(s.start, s.stop) for s in bb], indexing="ij")
    d2 = np.zeros(grids[0].shape)
    for g, c, r in zip(grids, center_zyx, radii):
        if r > 0:
            d2 += ((g - c) / r) ** 2
    sel = d2 <= 1.0
    if not sphere:
        sel &= grids[ax] == int(round(center_zyx[ax]))
    if constraint is not None:
        img, lo, hi = constraint
        v = img[bb]
        sel &= (v >= lo) & (v <= hi)
    patch = layer[bb]
    if value == 0 and only_label is not None:
        sel &= patch == only_label
    if not sel.any() or (patch[sel] == value).all():
        return None
    old = patch.copy()
    patch[sel] = value
    return bb, old


def fill_holes_slice(layer: np.ndarray, plane: str, index: int, value: int):
    """Fill enclosed holes of label ``value`` on one slice."""
    from scipy import ndimage

    ax = PLANE_AXIS[plane]
    sl = [slice(None)] * 3
    sl[ax] = slice(index, index + 1)
    bb = tuple(sl)
    patch = layer[bb]
    m = np.take(patch, 0, axis=ax) == value
    filled = ndimage.binary_fill_holes(m) & ~m & (np.take(patch, 0, axis=ax) == 0)
    if not filled.any():
        return None
    old = patch.copy()
    view = np.take(patch, 0, axis=ax)
    view[filled] = value
    idx = [slice(None)] * 3
    idx[ax] = 0
    patch[tuple(idx)] = view
    return bb, old


def delete_component(layer: np.ndarray, voxel_zyx):
    """Remove the whole 3-D lesion (all labels) that contains ``voxel_zyx``."""
    from scipy import ndimage

    z, y, x = (int(v) for v in voxel_zyx)
    if layer[z, y, x] == 0:
        return None
    cc, _ = ndimage.label(layer > 0, structure=np.ones((3, 3, 3), bool))
    comp = cc == cc[z, y, x]
    idx = np.argwhere(comp)
    bb = tuple(slice(int(a), int(b) + 1) for a, b in zip(idx.min(0), idx.max(0)))
    old = layer[bb].copy()
    layer[bb][comp[bb]] = 0
    return bb, old


def replace_all(layer: np.ndarray, new: np.ndarray):
    """Replace the whole layer (e.g. start from a model result)."""
    bb = tuple(slice(0, n) for n in layer.shape)
    old = layer.copy()
    layer[...] = new
    return bb, old
