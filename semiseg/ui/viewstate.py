"""State shared by all viewports of one case: cursor, window/level per sequence, overlay settings."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QObject, Signal

from semiseg.labels import LABELS


class ViewState(QObject):
    changed = Signal()          # repaint everything
    cursor_moved = Signal()     # cursor position changed

    def __init__(self):
        super().__init__()
        self.case = None
        self.cursor = [0, 0, 0]               # z, y, x
        self.window = {}                      # seq -> (low, high)
        self.overlay_layer = "manual"
        self.overlay_on = True
        self.opacity = 0.45
        self.outline = False
        self.label_visible = {k: True for k in LABELS}
        self.crosshair = True
        # Zoom and pan shared by every viewport that shows the same plane, so two sequences side by side stay
        # aligned while one of them is zoomed or dragged. Pan is a fraction of the displayed image size, which keeps
        # the same anatomy at the same place in viewports of the same size.
        self.link_views = True
        self.zoom = {}                        # plane -> zoom factor (1 = fit)
        self.pan = {}                         # plane -> (fx, fy)

    def reset_views(self, plane: str | None = None):
        for d in (self.zoom, self.pan):
            if plane is None:
                d.clear()
            else:
                d.pop(plane, None)

    def set_case(self, case):
        self.case = case
        self.window.clear()
        self.reset_views()
        z, y, x = case.shape
        self.cursor = [z // 2, y // 2, x // 2]
        lab = case.layers.get("manual")
        src = lab if lab is not None and lab.any() else next((v for v in case.layers.values() if v.any()), None)
        if src is not None:  # start on the tumour
            idx = np.argwhere(src > 0)
            self.cursor = [int(v) for v in idx.mean(0)]
        self.changed.emit()

    def auto_window(self, seq: str):
        a = self.case.array(seq)
        nz = a[a != 0]
        sample = nz[:: max(1, nz.size // 200000)] if nz.size else a.ravel()[::97]
        lo, hi = np.percentile(sample, [0.5, 99.5]) if sample.size else (0.0, 1.0)
        if hi <= lo:
            hi = lo + 1.0
        self.window[seq] = (float(lo), float(hi))
        return self.window[seq]

    def get_window(self, seq: str):
        return self.window.get(seq) or self.auto_window(seq)

    def set_cursor(self, zyx):
        shape = self.case.shape
        self.cursor = [int(min(max(0, v), n - 1)) for v, n in zip(zyx, shape)]
        self.cursor_moved.emit()
        self.changed.emit()
