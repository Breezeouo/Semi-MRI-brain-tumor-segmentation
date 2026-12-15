"""Viewports showing the same plane share zoom and pan, so different sequences stay aligned on screen."""
import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _case():
    import SimpleITK as sitk

    from semiseg.core.case import Case

    def img(seed):
        a = np.random.default_rng(seed).random((20, 64, 48)).astype(np.float32)
        im = sitk.GetImageFromArray(a)
        im.SetSpacing((1.0, 1.0, 3.0))
        return im

    return Case(case_id="T-00001-000", reference="t1c", images={"t1c": img(0), "t2f": img(1)})


def _views(app, link=True):
    from semiseg.ui.viewport import SliceView
    from semiseg.ui.viewstate import ViewState

    st = ViewState()
    st.link_views = link
    st.set_case(_case())
    a, b = SliceView(st, "t1c", "axial"), SliceView(st, "t2f", "axial")
    for v in (a, b):
        v.refresh_sequences()
        v.canvas.resize(300, 400)
    return st, a, b


def test_zoom_and_pan_follow_across_sequences(app):
    st, a, b = _views(app)
    a.canvas.zoom = 2.5
    a.canvas.pan_frac = (0.1, -0.2)
    assert b.canvas.zoom == 2.5 and b.canvas.pan_frac == (0.1, -0.2)
    ra, rb = a.canvas._current_rect(), b.canvas._current_rect()
    assert (ra.x(), ra.y(), ra.width(), ra.height()) == (rb.x(), rb.y(), rb.width(), rb.height())
    from PySide6.QtCore import QPointF

    p = QPointF(120, 230)
    assert a.canvas.voxel_at(p) == b.canvas.voxel_at(p)
    b.canvas.reset_view()
    assert a.canvas.zoom == 1.0 and a.canvas.pan_frac == (0.0, 0.0)


def test_other_planes_and_unlinked_views_are_independent(app):
    st, a, b = _views(app)
    b.set_plane("coronal")
    b.canvas.zoom = 3.0
    assert a.canvas.zoom == 1.0
    st2, c, d = _views(app, link=False)
    c.canvas.zoom = 2.0
    assert d.canvas.zoom == 1.0
