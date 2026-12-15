"""One slice view: a sequence, a plane, scrolling, zoom/pan, window/level, label overlay and painting.

Display convention (arrays are LPS-oriented: x -> patient Left, y -> Posterior, z -> Superior):
  axial    rows = anterior..posterior, columns = patient right..left   (radiological)
  coronal  rows = superior..inferior,  columns = patient right..left
  sagittal rows = superior..inferior,  columns = anterior..posterior
Pixels are drawn with their physical aspect ratio, so 5 mm slices look 5 mm tall in coronal/sagittal.
"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

from semiseg.labels import lut_rgba
from semiseg.io.sequences import SEQUENCE_NAMES

PLANES = ("axial", "coronal", "sagittal")
PLANE_ZH = {"axial": "軸狀 Axial", "coronal": "冠狀 Coronal", "sagittal": "矢狀 Sagittal"}
AXIS = {"axial": 0, "coronal": 1, "sagittal": 2}


def slice_2d(vol: np.ndarray, plane: str, index: int) -> np.ndarray:
    if plane == "axial":
        return vol[index]
    if plane == "coronal":
        return vol[:, index, :][::-1]
    return vol[:, :, index][::-1]


def pixel_spacing(spacing_zyx, plane: str):
    sz, sy, sx = spacing_zyx
    return {"axial": (sy, sx), "coronal": (sz, sx), "sagittal": (sz, sy)}[plane]


def to_voxel(plane: str, r: float, c: float, index: int, shape) -> list[float]:
    """Display row/column (floating) on a slice -> voxel (z, y, x)."""
    nz = shape[0]
    if plane == "axial":
        return [index, r, c]
    if plane == "coronal":
        return [nz - 1 - r, index, c]
    return [nz - 1 - r, c, index]


def from_voxel(plane: str, zyx, shape):
    """Voxel (z, y, x) -> (row, col) on the plane's display."""
    z, y, x = zyx
    nz = shape[0]
    if plane == "axial":
        return y, x
    if plane == "coronal":
        return nz - 1 - z, x
    return nz - 1 - z, y


class Canvas(QWidget):
    """The drawing surface. Mouse: wheel = slice, Ctrl+wheel = zoom, middle-drag = pan, right-drag = window/level,
    left = current tool (browse: move cursor)."""

    clicked_voxel = Signal(list, object)   # zyx, mouse event
    dragged_voxel = Signal(list, object)
    released = Signal()
    activated = Signal()
    hover_voxel = Signal(list)

    def __init__(self, view: "SliceView"):
        super().__init__(view)
        self.view = view
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumSize(160, 160)
        self._zoom = 1.0                   # used only when the viewports are not linked
        self._pan = (0.0, 0.0)
        self._drag = None
        self._lut = None
        self._lut_alpha = None

    # ---- zoom / pan (shared per plane through ViewState when linked)
    @property
    def zoom(self) -> float:
        st = self.view.state
        return st.zoom.get(self.view.plane, 1.0) if st.link_views else self._zoom

    @zoom.setter
    def zoom(self, value: float):
        st = self.view.state
        if st.link_views:
            st.zoom[self.view.plane] = value
            st.changed.emit()          # repaint the other viewports of this plane
        else:
            self._zoom = value
        self.update()

    @property
    def pan_frac(self):
        st = self.view.state
        return st.pan.get(self.view.plane, (0.0, 0.0)) if st.link_views else self._pan

    @pan_frac.setter
    def pan_frac(self, value):
        st = self.view.state
        if st.link_views:
            st.pan[self.view.plane] = (float(value[0]), float(value[1]))
            st.changed.emit()
        else:
            self._pan = (float(value[0]), float(value[1]))
        self.update()

    # ---- geometry
    def image_rect(self, shape2d, pix):
        h, w = shape2d
        ph, pw = pix
        phys_w, phys_h = w * pw, h * ph
        avail_w, avail_h = max(1, self.width()), max(1, self.height())
        scale = min(avail_w / phys_w, avail_h / phys_h) * self.zoom
        dw, dh = phys_w * scale, phys_h * scale
        fx, fy = self.pan_frac
        x0 = (avail_w - dw) / 2 + fx * dw
        y0 = (avail_h - dh) / 2 + fy * dh
        return QRectF(x0, y0, dw, dh)

    def _current_rect(self):
        st = self.view.state
        return self.image_rect(self.view.current_shape2d(), pixel_spacing(st.case.spacing_zyx, self.view.plane))

    def widget_to_rc(self, pos):
        st = self.view.state
        if st.case is None:
            return None
        shape2d = self.view.current_shape2d()
        rect = self.image_rect(shape2d, pixel_spacing(st.case.spacing_zyx, self.view.plane))
        r = (pos.y() - rect.top()) / rect.height() * shape2d[0] - 0.5
        c = (pos.x() - rect.left()) / rect.width() * shape2d[1] - 0.5
        return r, c

    def voxel_at(self, pos):
        rc = self.widget_to_rc(pos)
        if rc is None:
            return None
        st = self.view.state
        v = to_voxel(self.view.plane, rc[0], rc[1], self.view.index(), st.case.shape)
        if any(round(a) < 0 or round(a) >= n for a, n in zip(v, st.case.shape)):
            return None
        return v

    # ---- painting
    def paintEvent(self, _ev):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(12, 14, 18))
        st = self.view.state
        if st.case is None or self.view.seq not in st.case.images:
            p.setPen(QColor(150, 155, 165))
            p.drawText(self.rect(), Qt.AlignCenter, "尚未載入影像")
            return
        case, plane, idx = st.case, self.view.plane, self.view.index()
        img = slice_2d(case.array(self.view.seq), plane, idx)
        lo, hi = st.get_window(self.view.seq)
        g = np.clip((img - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)
        g = np.ascontiguousarray(g)
        qimg = QImage(g.data, g.shape[1], g.shape[0], g.strides[0], QImage.Format_Grayscale8)
        rect = self.image_rect(g.shape, pixel_spacing(case.spacing_zyx, plane))
        p.setRenderHint(QPainter.SmoothPixmapTransform, self.zoom < 2.5)
        p.drawImage(rect, qimg)

        layer = case.layers.get(st.overlay_layer)
        if st.overlay_on and layer is not None:
            lab = np.ascontiguousarray(slice_2d(layer, plane, idx))
            if lab.any():
                rgba = self._overlay_rgba(lab)
                q2 = QImage(rgba.data, rgba.shape[1], rgba.shape[0], rgba.strides[0], QImage.Format_RGBA8888)
                p.setRenderHint(QPainter.SmoothPixmapTransform, False)
                p.drawImage(rect, q2)

        if st.crosshair:
            r, c = from_voxel(plane, st.cursor, case.shape)
            sh = g.shape
            x = rect.left() + (c + 0.5) / sh[1] * rect.width()
            y = rect.top() + (r + 0.5) / sh[0] * rect.height()
            pen = QPen(QColor(80, 180, 255, 150))
            pen.setWidth(1)
            p.setPen(pen)
            p.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
            p.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))

        tool = self.view.tool_preview()
        if tool is not None and self.underMouse() and self._last_pos is not None:
            radius_mm = tool
            pix = pixel_spacing(case.spacing_zyx, plane)
            rx = radius_mm / pix[1] / g.shape[1] * rect.width()
            ry = radius_mm / pix[0] / g.shape[0] * rect.height()
            p.setPen(QPen(QColor(255, 255, 255, 200), 1, Qt.DashLine))
            p.setBrush(Qt.NoBrush)
            p.drawEllipse(self._last_pos, rx, ry)

        # header text
        p.setPen(QColor(220, 225, 235))
        f = QFont(self.font())
        f.setPointSizeF(max(8.0, f.pointSizeF()))
        p.setFont(f)
        n = case.shape[AXIS[plane]]
        p.drawText(8, 18, f"{self.view.seq.upper()}  {SEQUENCE_NAMES.get(self.view.seq, '')}")
        p.drawText(8, self.height() - 8, f"{PLANE_ZH[plane]}  {idx + 1}/{n}")
        lo_s, hi_s = st.get_window(self.view.seq)
        p.drawText(self.width() - 170, self.height() - 8, f"W {hi_s - lo_s:.0f}  L {(hi_s + lo_s) / 2:.0f}")
        orient = {"axial": ("R", "L", "A", "P"), "coronal": ("R", "L", "S", "I"), "sagittal": ("A", "P", "S", "I")}[plane]
        p.setPen(QColor(255, 200, 90))
        # side markers stay inside the widget even when the image fills it
        cy = min(max(rect.center().y(), 30.0), self.height() - 30.0)
        cx = min(max(rect.center().x(), 30.0), self.width() - 30.0)
        p.drawText(QRectF(max(2.0, rect.left() - 20), cy - 8, 16, 16), Qt.AlignCenter, orient[0])
        p.drawText(QRectF(min(self.width() - 18.0, rect.right() + 4), cy - 8, 16, 16), Qt.AlignCenter, orient[1])
        p.drawText(QRectF(cx - 8, max(22.0, rect.top() - 18), 16, 16), Qt.AlignCenter, orient[2])
        p.drawText(QRectF(cx - 8, min(self.height() - 34.0, rect.bottom() + 2), 16, 16), Qt.AlignCenter, orient[3])
        if self.view.active:
            p.setPen(QPen(QColor(80, 180, 255), 2))
            p.setBrush(Qt.NoBrush)
            p.drawRect(self.rect().adjusted(1, 1, -1, -1))

    _last_pos = None

    def _overlay_rgba(self, lab: np.ndarray) -> np.ndarray:
        st = self.view.state
        alpha = int(round(st.opacity * 255))
        if self._lut is None or self._lut_alpha != alpha:
            self._lut, self._lut_alpha = lut_rgba(alpha), alpha
        lut = self._lut.copy()
        for k, vis in st.label_visible.items():
            if not vis:
                lut[k, 3] = 0
        if st.outline:
            from scipy import ndimage

            edge = lab != ndimage.grey_erosion(lab, size=(3, 3))
            lab = np.where(edge, lab, 0).astype(np.uint8)
            lut[1:, 3] = np.where(lut[1:, 3] > 0, 255, 0)
        return np.ascontiguousarray(lut[lab])

    # ---- mouse / keyboard
    def mousePressEvent(self, ev):
        self.activated.emit()
        self.setFocus()
        b = ev.button()
        if b == Qt.MiddleButton or (b == Qt.LeftButton and ev.modifiers() & Qt.AltModifier):
            if self.view.state.case is not None:
                r = self._current_rect()
                self._drag = ("pan", ev.position(), (self.pan_frac, r.width(), r.height()))
        elif b == Qt.RightButton:
            st = self.view.state
            if st.case is not None:
                self._drag = ("wl", ev.position(), st.get_window(self.view.seq))
        elif b == Qt.LeftButton:
            v = self.voxel_at(ev.position())
            if v is not None:
                self._drag = ("tool", None, None)
                self.clicked_voxel.emit(v, ev)

    def mouseMoveEvent(self, ev):
        self._last_pos = ev.position()
        v = self.voxel_at(ev.position())
        if v is not None:
            self.hover_voxel.emit(v)
        if self._drag is None:
            if self.view.tool_preview() is not None:
                self.update()
            return
        kind, start, ref = self._drag
        if kind == "pan":
            d = ev.position() - start
            (fx, fy), dw, dh = ref
            self.pan_frac = (fx + d.x() / max(dw, 1.0), fy + d.y() / max(dh, 1.0))
        elif kind == "wl":
            lo, hi = ref
            width, level = hi - lo, (hi + lo) / 2
            d = ev.position() - start
            span = max(width, 1e-3)
            width = max(span * 0.01, width + d.x() * span / 300.0)
            level = level - d.y() * span / 300.0
            self.view.state.window[self.view.seq] = (level - width / 2, level + width / 2)
            self.view.state.changed.emit()
        elif kind == "tool" and v is not None:
            self.dragged_voxel.emit(v, ev)

    def mouseReleaseEvent(self, ev):
        if self._drag and self._drag[0] == "tool":
            self.released.emit()
        self._drag = None

    def leaveEvent(self, _ev):
        self._last_pos = None
        self.update()

    def wheelEvent(self, ev):
        self.activated.emit()
        steps = ev.angleDelta().y() / 120.0
        if ev.modifiers() & Qt.ControlModifier:
            self.zoom = float(min(20.0, max(0.25, self.zoom * (1.15 ** steps))))
        else:
            self.view.step_slice(-1 if steps > 0 else 1)

    def keyPressEvent(self, ev):
        k = ev.key()
        if k in (Qt.Key_Up, Qt.Key_PageUp):
            self.view.step_slice(-1)
        elif k in (Qt.Key_Down, Qt.Key_PageDown):
            self.view.step_slice(1)
        elif k in (Qt.Key_Plus, Qt.Key_Equal):
            self.zoom = min(20.0, self.zoom * 1.25)
        elif k == Qt.Key_Minus:
            self.zoom = max(0.25, self.zoom / 1.25)
        elif k == Qt.Key_R:
            self.reset_view()
        else:
            super().keyPressEvent(ev)

    def reset_view(self):
        """R: back to the fitted view (for every linked viewport of this plane)."""
        st = self.view.state
        self._zoom, self._pan = 1.0, (0.0, 0.0)
        if st.link_views:
            st.reset_views(self.view.plane)
            st.changed.emit()
        self.update()


class SliceView(QWidget):
    """Header (sequence + plane pickers) above a Canvas."""

    activated = Signal(object)

    def __init__(self, state, seq="t1c", plane="axial", parent=None):
        super().__init__(parent)
        self.state = state
        self.seq = seq
        self.plane = plane
        self.active = False
        self.tool_preview = lambda: None
        self.seq_box = QComboBox()
        self.plane_box = QComboBox()
        for pl in PLANES:
            self.plane_box.addItem(PLANE_ZH[pl], pl)
        self.plane_box.setCurrentIndex(PLANES.index(plane))
        head = QHBoxLayout()
        head.setContentsMargins(2, 2, 2, 0)
        head.addWidget(QLabel("序列"))
        head.addWidget(self.seq_box, 1)
        head.addWidget(QLabel("切面"))
        head.addWidget(self.plane_box, 1)
        self.canvas = Canvas(self)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(1)
        lay.addLayout(head)
        lay.addWidget(self.canvas, 1)
        self.seq_box.currentIndexChanged.connect(self._seq_changed)
        self.plane_box.currentIndexChanged.connect(self._plane_changed)
        self.canvas.activated.connect(lambda: self.activated.emit(self))
        state.changed.connect(self.canvas.update)

    def refresh_sequences(self):
        case = self.state.case
        self.seq_box.blockSignals(True)
        self.seq_box.clear()
        if case is not None:
            for s in [q for q in ("t1n", "t1c", "t2w", "t2f") if q in case.images]:
                self.seq_box.addItem(s.upper(), s)
            if self.seq not in case.images:
                self.seq = case.reference
            self.seq_box.setCurrentIndex(max(0, self.seq_box.findData(self.seq)))
        self.seq_box.blockSignals(False)
        self.canvas.update()

    def _seq_changed(self, i):
        if i >= 0:
            self.seq = self.seq_box.itemData(i)
            self.canvas.update()

    def _plane_changed(self, i):
        self.plane = self.plane_box.itemData(i)
        if self.state.link_views:   # join the zoom / pan the other viewports of this plane already use
            self.canvas.update()
        else:
            self.canvas.reset_view()

    def set_seq(self, seq):
        i = self.seq_box.findData(seq)
        if i >= 0:
            self.seq_box.setCurrentIndex(i)

    def set_plane(self, plane):
        self.plane_box.setCurrentIndex(PLANES.index(plane))

    def index(self) -> int:
        return int(self.state.cursor[AXIS[self.plane]])

    def current_shape2d(self):
        z, y, x = self.state.case.shape
        return {"axial": (y, x), "coronal": (z, x), "sagittal": (z, y)}[self.plane]

    def step_slice(self, d: int):
        st = self.state
        if st.case is None:
            return
        cur = list(st.cursor)
        ax = AXIS[self.plane]
        # axial: scrolling down the screen goes inferior (lower z); coronal/sagittal follow the array order
        cur[ax] = cur[ax] - d if ax == 0 else cur[ax] + d
        st.set_cursor(cur)

    def set_active(self, on: bool):
        self.active = on
        self.canvas.update()
