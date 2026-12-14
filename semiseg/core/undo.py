"""Undo / redo for label edits, stored as (bounding box, patch before, patch after)."""
from __future__ import annotations

import numpy as np


class UndoStack:
    def __init__(self, limit_bytes: int = 512 * 1024 * 1024):
        self._undo: list = []
        self._redo: list = []
        self.limit = limit_bytes

    def push(self, layer_name: str, layer: np.ndarray, record) -> None:
        if record is None:
            return
        bb, old = record
        self._undo.append((layer_name, bb, old, layer[bb].copy()))
        self._redo.clear()
        while sum(o.nbytes + n.nbytes for _, _, o, n in self._undo) > self.limit and len(self._undo) > 1:
            self._undo.pop(0)

    def undo(self, layers: dict):
        if not self._undo:
            return None
        name, bb, old, new = self._undo.pop()
        layers[name][bb] = old
        self._redo.append((name, bb, old, new))
        return name

    def redo(self, layers: dict):
        if not self._redo:
            return None
        name, bb, old, new = self._redo.pop()
        layers[name][bb] = new
        self._undo.append((name, bb, old, new))
        return name

    def clear(self):
        self._undo.clear()
        self._redo.clear()

    @property
    def can_undo(self):
        return bool(self._undo)

    @property
    def can_redo(self):
        return bool(self._redo)
