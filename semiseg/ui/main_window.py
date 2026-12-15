"""Main window: case list | viewer grid | tool tabs (model, edit, display, lesions, note)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction, QActionGroup, QColor, QKeySequence
from PySide6.QtWidgets import (QAbstractItemView, QButtonGroup, QCheckBox, QComboBox, QDockWidget, QDoubleSpinBox, QFormLayout, QGridLayout,
                               QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMainWindow, QMessageBox, QPlainTextEdit,
                               QProgressBar, QPushButton, QRadioButton, QSlider, QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout,
                               QWidget)

from semiseg import __version__
from semiseg.core import editing
from semiseg.core.case import MANUAL, STATUS_ZH, STATUSES, model_layer
from semiseg.core.lesions import lesion_table
from semiseg.core.undo import UndoStack
from semiseg.core.workspace import Workspace
from semiseg.inference.bundle import load_bundles
from semiseg.inference.engine import run_model
from semiseg.io.export import export_case
from semiseg.io.loader import build_case
from semiseg.labels import ET, LABELS, NCR, SNFH
from semiseg.ui.export_dialog import ExportDialog
from semiseg.ui.import_dialog import ImportDialog
from semiseg.ui.settings import AppSettings, SettingsDialog
from semiseg.ui.viewport import AXIS, SliceView
from semiseg.ui.viewstate import ViewState
from semiseg.ui.workers import run_in_thread

LAYOUTS = {"1x1": (1, 1), "1x2": (1, 2), "2x1": (2, 1), "2x2": (2, 2)}
DEFAULT_VIEWS = [("t1c", "axial"), ("t2f", "axial"), ("t1c", "coronal"), ("t1c", "sagittal")]
TOOLS = {"browse": "瀏覽", "brush": "畫筆", "erase": "橡皮擦", "fill": "填洞", "delete": "刪除病灶"}
LAYER_ZH = {MANUAL: "人工標註", "imported": "匯入的標籤"}


def layer_title(name: str) -> str:
    if name.startswith("model_"):
        return f"模型 {name[6:]}"
    return LAYER_ZH.get(name, name)


class ViewerGrid(QWidget):
    def __init__(self, state: ViewState, parent=None):
        super().__init__(parent)
        self.state = state
        self.views = [SliceView(state, s, p) for s, p in DEFAULT_VIEWS]
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setSpacing(3)
        self.active = self.views[0]
        for v in self.views:
            v.activated.connect(self.set_active)
        self.mode = "2x2"
        self.set_layout("2x2")
        self.set_active(self.views[0])

    def set_layout(self, mode: str):
        self.mode = mode
        rows, cols = LAYOUTS[mode]
        for v in self.views:
            self.grid.removeWidget(v)
            v.setVisible(False)
        for i in range(rows * cols):
            self.grid.addWidget(self.views[i], i // cols, i % cols)
            self.views[i].setVisible(True)
        if not self.active.isVisible():
            self.set_active(self.views[0])

    def visible_views(self):
        return [v for v in self.views if v.isVisible()]

    def set_active(self, view):
        self.active = view
        for v in self.views:
            v.set_active(v is view)

    def refresh_sequences(self):
        for v in self.views:
            v.refresh_sequences()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"SemiSeg {__version__}  半自動腦瘤分割標註系統")
        self.resize(1500, 920)
        self.settings = AppSettings()
        self.state = ViewState()
        self.undo = UndoStack()
        self.case = None
        self.dirty = False
        self.tool = "browse"
        self.label = ET
        self._stroke_before = None
        self._job_running = False
        self.workspace = Workspace(self.settings.get("workspace"))
        self.bundles = load_bundles(self.settings.get("models_dir"))

        self.grid = ViewerGrid(self.state)
        self.setCentralWidget(self.grid)
        for v in self.grid.views:
            v.canvas.clicked_voxel.connect(lambda vox, ev, view=v: self._on_press(view, vox, ev))
            v.canvas.dragged_voxel.connect(lambda vox, ev, view=v: self._on_drag(view, vox, ev))
            v.canvas.released.connect(self._on_release)
            v.canvas.hover_voxel.connect(lambda vox, view=v: self._on_hover(view, vox))
            v.tool_preview = lambda: self.radius.value() if self.tool in ("brush", "erase") else None

        self._build_case_dock()
        self._build_tools_dock()
        self._build_menus()
        self.status_label = QLabel("")
        self.statusBar().addPermanentWidget(self.status_label, 1)
        self.lesion_timer = QTimer(self, singleShot=True, interval=400, timeout=self._refresh_lesions)
        self.autosave = QTimer(self, interval=max(10, self.settings.get("autosave_s")) * 1000, timeout=self._autosave)
        self.autosave.start()
        self.state.cursor_moved.connect(self._update_status)
        self.refresh_case_list()
        self._refresh_models()
        if not self.bundles:
            self.statusBar().showMessage(f"找不到模型：請在「設定」指定模型資料夾（目前：{self.settings.get('models_dir')}）", 15000)

    # ================= docks
    def _build_case_dock(self):
        dock = QDockWidget("案例清單", self)
        dock.setObjectName("cases")
        w = QWidget()
        v = QVBoxLayout(w)
        self.ws_label = QLabel()
        self.ws_label.setWordWrap(True)
        v.addWidget(self.ws_label)
        row = QHBoxLayout()
        b_imp = QPushButton("匯入…")
        b_imp.clicked.connect(self.import_case)
        b_ref = QPushButton("重新整理")
        b_ref.clicked.connect(self.refresh_case_list)
        row.addWidget(b_imp)
        row.addWidget(b_ref)
        v.addLayout(row)
        self.case_table = QTableWidget(0, 3)
        self.case_table.setHorizontalHeaderLabels(["案例", "狀態", "序列"])
        self.case_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.case_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.case_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.case_table.cellDoubleClicked.connect(lambda r, _c: self.open_case(self.case_table.item(r, 0).text()))
        v.addWidget(self.case_table, 1)
        v.addWidget(QLabel("雙擊開啟案例"))
        dock.setWidget(w)
        self.addDockWidget(Qt.LeftDockWidgetArea, dock)

    def _build_tools_dock(self):
        dock = QDockWidget("工具", self)
        dock.setObjectName("tools")
        tabs = QTabWidget()
        tabs.addTab(self._model_tab(), "模型")
        tabs.addTab(self._edit_tab(), "編修")
        tabs.addTab(self._display_tab(), "顯示")
        tabs.addTab(self._lesion_tab(), "病灶")
        tabs.addTab(self._note_tab(), "備註")
        dock.setWidget(tabs)
        dock.setMinimumWidth(380)
        self.addDockWidget(Qt.RightDockWidgetArea, dock)

    def _model_tab(self):
        w = QWidget()
        v = QVBoxLayout(w)
        self.model_box = QGroupBox("可用模型")
        self.model_layout = QVBoxLayout(self.model_box)
        v.addWidget(self.model_box)
        self.run_progress = QProgressBar()
        self.run_progress.setVisible(False)
        v.addWidget(self.run_progress)
        self.run_msg = QLabel("")
        self.run_msg.setWordWrap(True)
        v.addWidget(self.run_msg)
        g = QGroupBox("建立人工標註起點")
        gl = QVBoxLayout(g)
        row = QHBoxLayout()
        self.start_from = QComboBox()
        row.addWidget(self.start_from, 1)
        b = QPushButton("複製為人工標註")
        b.clicked.connect(self.start_manual_from_layer)
        row.addWidget(b)
        gl.addLayout(row)
        self.merge_btn = QPushButton("合併：V2 病灶 ＋ D007 水腫 → 人工標註（V2 未執行時用 V2-ENS）")
        self.merge_btn.clicked.connect(self.merge_models)
        gl.addWidget(self.merge_btn)
        b2 = QPushButton("清空人工標註")
        b2.clicked.connect(self.clear_manual)
        gl.addWidget(b2)
        v.addWidget(g)
        hint = QLabel("提示：CPU 上一次推論約需數分鐘；「設定」可調整執行緒與速度。D007 需要四個序列，V2 只需 T1c；V2-ENS 為五折集成，敏感度較高但慢約 5 倍、偽陽性較多。")
        hint.setWordWrap(True)
        v.addWidget(hint)
        v.addStretch(1)
        return w

    def _edit_tab(self):
        w = QWidget()
        v = QVBoxLayout(w)
        g = QGroupBox("工具（快捷鍵 V/B/E/F/D）")
        gl = QGridLayout(g)
        self.tool_group = QButtonGroup(self)
        for i, (key, name) in enumerate(TOOLS.items()):
            r = QRadioButton(name)
            r.setProperty("tool", key)
            self.tool_group.addButton(r, i)
            gl.addWidget(r, i // 3, i % 3)
            if key == "browse":
                r.setChecked(True)
        self.tool_group.buttonClicked.connect(lambda b: self.set_tool(b.property("tool")))
        v.addWidget(g)
        g2 = QGroupBox("標籤（BraTS 2023，快捷鍵 1/2/3）")
        gl2 = QVBoxLayout(g2)
        self.label_group = QButtonGroup(self)
        for code in (NCR, SNFH, ET):
            info = LABELS[code]
            r = QRadioButton(f"{code}  {info['key']}  {info['zh']}")
            rgb = info["rgb"]
            r.setStyleSheet(f"QRadioButton {{ color: rgb({rgb[0]},{rgb[1]},{rgb[2]}); font-weight: 600; }}")
            self.label_group.addButton(r, code)
            gl2.addWidget(r)
        self.label_group.button(ET).setChecked(True)
        self.label_group.idClicked.connect(self.set_label)
        v.addWidget(g2)
        g3 = QGroupBox("畫筆")
        f = QFormLayout(g3)
        self.radius = QDoubleSpinBox()
        self.radius.setRange(0.5, 50.0)
        self.radius.setSingleStep(0.5)
        self.radius.setValue(3.0)
        self.radius.setSuffix(" mm")
        f.addRow("半徑（[ 與 ] 調整）", self.radius)
        self.sphere = QCheckBox("3D 球形（同時影響相鄰切片）")
        f.addRow("", self.sphere)
        self.erase_only_label = QCheckBox("橡皮擦只擦目前標籤")
        f.addRow("", self.erase_only_label)
        self.constrain = QCheckBox("只塗在亮度範圍內")
        f.addRow("", self.constrain)
        rng = QHBoxLayout()
        self.c_lo = QDoubleSpinBox()
        self.c_hi = QDoubleSpinBox()
        for sb in (self.c_lo, self.c_hi):
            sb.setRange(-1e7, 1e7)
            sb.setDecimals(1)
        rng.addWidget(self.c_lo)
        rng.addWidget(QLabel("～"))
        rng.addWidget(self.c_hi)
        b = QPushButton("取目前視窗")
        b.clicked.connect(self._constraint_from_window)
        rng.addWidget(b)
        f.addRow("範圍", rng)
        v.addWidget(g3)
        row = QHBoxLayout()
        self.b_undo = QPushButton("復原 Ctrl+Z")
        self.b_undo.clicked.connect(self.do_undo)
        self.b_redo = QPushButton("重做 Ctrl+Y")
        self.b_redo.clicked.connect(self.do_redo)
        row.addWidget(self.b_undo)
        row.addWidget(self.b_redo)
        v.addLayout(row)
        help_ = QLabel("滑鼠：滾輪＝換切片；Ctrl＋滾輪＝縮放；中鍵或 Alt＋左鍵拖曳＝平移；右鍵拖曳＝亮度/對比；左鍵＝目前工具。"
                       "編修一律作用在「人工標註」圖層。")
        help_.setWordWrap(True)
        v.addWidget(help_)
        v.addStretch(1)
        return w

    def _display_tab(self):
        w = QWidget()
        v = QVBoxLayout(w)
        g = QGroupBox("版面")
        h = QHBoxLayout(g)
        self.layout_btns = QButtonGroup(self)
        for i, m in enumerate(LAYOUTS):
            r = QRadioButton(m.replace("x", "×"))
            r.setProperty("mode", m)
            self.layout_btns.addButton(r, i)
            h.addWidget(r)
            if m == "2x2":
                r.setChecked(True)
        self.layout_btns.buttonClicked.connect(lambda b: self.grid.set_layout(b.property("mode")))
        v.addWidget(g)
        g2 = QGroupBox("疊圖")
        f = QFormLayout(g2)
        self.overlay_layer = QComboBox()
        self.overlay_layer.currentIndexChanged.connect(self._overlay_changed)
        f.addRow("顯示圖層", self.overlay_layer)
        self.overlay_on = QCheckBox("顯示遮罩（O）")
        self.overlay_on.setChecked(True)
        self.overlay_on.toggled.connect(self._display_changed)
        f.addRow("", self.overlay_on)
        self.outline = QCheckBox("只顯示輪廓")
        self.outline.toggled.connect(self._display_changed)
        f.addRow("", self.outline)
        self.opacity = QSlider(Qt.Horizontal)
        self.opacity.setRange(5, 100)
        self.opacity.setValue(45)
        self.opacity.valueChanged.connect(self._display_changed)
        f.addRow("透明度", self.opacity)
        self.label_vis = {}
        for code, info in LABELS.items():
            cb = QCheckBox(f"{info['key']} {info['zh']}")
            cb.setChecked(True)
            cb.toggled.connect(self._display_changed)
            self.label_vis[code] = cb
            f.addRow("", cb)
        self.crosshair = QCheckBox("十字線")
        self.crosshair.setChecked(True)
        self.crosshair.toggled.connect(self._display_changed)
        f.addRow("", self.crosshair)
        v.addWidget(g2)
        g3 = QGroupBox("亮度 / 對比（作用中的視窗）")
        f3 = QFormLayout(g3)
        self.wl_level = QSlider(Qt.Horizontal)
        self.wl_width = QSlider(Qt.Horizontal)
        for s in (self.wl_level, self.wl_width):
            s.setRange(0, 1000)
            s.sliderMoved.connect(self._wl_sliders)
        f3.addRow("亮度 (level)", self.wl_level)
        f3.addRow("對比 (window)", self.wl_width)
        b = QPushButton("自動亮度")
        b.clicked.connect(self._wl_auto)
        f3.addRow("", b)
        self.link_views = QCheckBox("各視窗同步縮放與平移（同一切面）")
        self.link_views.setChecked(True)
        self.link_views.setToolTip("開啟時，放大或拖曳任一視窗，其他顯示相同切面的視窗會一起移動，方便對照不同序列。")
        self.link_views.toggled.connect(self._link_views_changed)
        f3.addRow("", self.link_views)
        b2 = QPushButton("重設縮放與平移（R）")
        b2.clicked.connect(self._reset_all_views)
        f3.addRow("", b2)
        v.addWidget(g3)
        v.addStretch(1)
        return w

    def _reset_all_views(self):
        self.state.reset_views()
        for v in self.grid.views:
            v.canvas.reset_view()

    def _link_views_changed(self, on: bool):
        """Turning linking on lines every viewport up on the active one; turning it off keeps the current view."""
        st, act = self.state, self.grid.active.canvas
        if on:
            z, p = act._zoom, act._pan
            st.link_views = True
            st.reset_views()
            st.zoom[self.grid.active.plane], st.pan[self.grid.active.plane] = z, p
        else:
            for v in self.grid.views:
                v.canvas._zoom, v.canvas._pan = v.canvas.zoom, v.canvas.pan_frac
            st.link_views = False
        st.changed.emit()

    def _lesion_tab(self):
        w = QWidget()
        v = QVBoxLayout(w)
        self.lesion_src = QLabel("")
        v.addWidget(self.lesion_src)
        self.lesion_table = QTableWidget(0, 6)
        self.lesion_table.setHorizontalHeaderLabels(["#", "直徑 mm", "體積 ml", "信心", "NCR/SNFH/ET 體素", "位置 z,y,x"])
        self.lesion_table.horizontalHeader().setSectionResizeMode(4, QHeaderView.Stretch)
        self.lesion_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.lesion_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.lesion_table.cellClicked.connect(self._lesion_clicked)
        v.addWidget(self.lesion_table, 1)
        b = QPushButton("刪除選取的病灶（人工標註）")
        b.clicked.connect(self._delete_selected_lesion)
        v.addWidget(b)
        v.addWidget(QLabel("信心＝模型在該病灶內的平均前景機率。點選列可跳到病灶。"))
        self._lesions = []
        return w

    def _note_tab(self):
        w = QWidget()
        f = QFormLayout(w)
        self.status_box = QComboBox()
        for s in STATUSES:
            self.status_box.addItem(STATUS_ZH[s], s)
        self.status_box.currentIndexChanged.connect(self._note_changed)
        f.addRow("狀態", self.status_box)
        self.annotator = QLineEdit(self.settings.get("annotator"))
        self.annotator.textEdited.connect(self._note_changed)
        f.addRow("標註者", self.annotator)
        self.note = QPlainTextEdit()
        self.note.setPlaceholderText("案例備註，例如：影像品質、不確定的病灶、需要醫師確認的地方…")
        self.note.textChanged.connect(self._note_changed)
        f.addRow("備註", self.note)
        self.history = QPlainTextEdit()
        self.history.setReadOnly(True)
        self.history.setMaximumHeight(160)
        f.addRow("紀錄", self.history)
        return w

    def _build_menus(self):
        mb = self.menuBar()
        m = mb.addMenu("檔案")
        self._act(m, "開啟工作區…", self.open_workspace)
        self._act(m, "匯入案例…", self.import_case, "Ctrl+I")
        self._act(m, "儲存", self.save_case, QKeySequence.Save)
        self._act(m, "匯出 BraTS…", self.export, "Ctrl+E")
        m.addSeparator()
        self._act(m, "安裝模型套件（.zip）…", self.install_models)
        self._act(m, "設定…", self.open_settings)
        self._act(m, "結束", self.close, QKeySequence.Quit)
        e = mb.addMenu("編輯")
        self._act(e, "復原", self.do_undo, QKeySequence.Undo)
        self._act(e, "重做", self.do_redo, "Ctrl+Y")
        for key, name in TOOLS.items():
            sc = {"browse": "V", "brush": "B", "erase": "E", "fill": "F", "delete": "D"}[key]
            self._act(e, name, lambda k=key: self.set_tool(k), sc)
        for code in (NCR, SNFH, ET):
            self._act(e, f"標籤 {LABELS[code]['key']}", lambda c=code: self.set_label(c), str(code))
        self._act(e, "縮小畫筆", lambda: self.radius.setValue(self.radius.value() - 0.5), "[")
        self._act(e, "放大畫筆", lambda: self.radius.setValue(self.radius.value() + 0.5), "]")
        vmenu = mb.addMenu("檢視")
        grp = QActionGroup(self)
        for mode in LAYOUTS:
            a = self._act(vmenu, f"版面 {mode.replace('x', '×')}", lambda md=mode: self._set_layout(md))
            a.setCheckable(True)
            a.setChecked(mode == "2x2")
            grp.addAction(a)
        self._act(vmenu, "顯示/隱藏遮罩", lambda: self.overlay_on.toggle(), "O")
        h = mb.addMenu("說明")
        self._act(h, "操作說明", self.show_help, QKeySequence.HelpContents)
        self._act(h, "關於", lambda: QMessageBox.about(self, "關於 SemiSeg", f"SemiSeg {__version__}\n半自動腦瘤分割標註系統\n"
                                                         "nnU-Net v2 模型（D007、V2、V2-ENS）＋ HD-BET；BraTS 2023 標籤規則。\n僅供研究使用，非醫療器材。"))

    def _act(self, menu, text, fn, shortcut=None):
        a = QAction(text, self)
        if shortcut:
            a.setShortcut(QKeySequence(shortcut))
        a.triggered.connect(fn)
        menu.addAction(a)
        return a

    def _set_layout(self, mode):
        self.grid.set_layout(mode)
        for b in self.layout_btns.buttons():
            b.setChecked(b.property("mode") == mode)

    # ================= workspace / cases
    def refresh_case_list(self):
        self.ws_label.setText(f"工作區：{self.workspace.root}")
        rows = self.workspace.summaries()
        t = self.case_table
        t.setRowCount(len(rows))
        colors = {"new": QColor(160, 160, 160), "model_done": QColor(90, 150, 230), "in_progress": QColor(230, 170, 40), "done": QColor(70, 180, 90)}
        for i, r in enumerate(rows):
            t.setItem(i, 0, QTableWidgetItem(r["case_id"]))
            it = QTableWidgetItem(STATUS_ZH.get(r["status"], r["status"]))
            it.setForeground(colors.get(r["status"], QColor(0, 0, 0)))
            t.setItem(i, 1, it)
            t.setItem(i, 2, QTableWidgetItem(",".join(s.upper() for s in r["sequences"])))

    def open_workspace(self):
        from PySide6.QtWidgets import QFileDialog

        d = QFileDialog.getExistingDirectory(self, "選擇或建立工作區資料夾", str(self.workspace.root))
        if d:
            self.save_case()
            self.workspace = Workspace(d)
            self.settings.set("workspace", d)
            self.refresh_case_list()

    def import_case(self, paths=None):
        dlg = ImportDialog(self.workspace.next_case_id(), self)
        if paths:
            dlg.add_paths(paths)
        if not dlg.exec():
            return
        sources, case_id = dlg.sources, dlg.case_id.text().strip()
        if (self.workspace.root / "cases" / case_id).exists():
            QMessageBox.warning(self, "匯入", f"案例 {case_id} 已存在。")
            return
        self.save_case()
        hint = "; ".join(f"{s.seq or 'label'}={s.path}" for s in sources if s.seq or s.is_label)
        self._busy(True, "匯入與對位中…")

        def job(progress):
            case = build_case(sources, case_id, register=self.settings.get("register"), progress=progress)
            self.workspace.add_case(case, source_hint=hint)
            return case

        run_in_thread(self, job, on_done=self._imported, on_error=self._job_failed, on_progress=self._job_progress)

    def _imported(self, case):
        self._busy(False, f"已匯入 {case.case_id}")
        self.refresh_case_list()
        self._set_case(case)

    def open_case(self, case_id: str):
        if self.case is not None and self.case.case_id == case_id:
            return
        if self._job_running:
            QMessageBox.information(self, "請稍候", "模型或匯入正在執行，完成後再切換案例。")
            return
        self.save_case()
        try:
            case = self.workspace.load(case_id)
        except Exception as e:
            QMessageBox.warning(self, "開啟失敗", str(e))
            return
        self._set_case(case)

    def _set_case(self, case):
        self.case = case
        self.undo.clear()
        self.dirty = False
        self.state.set_case(case)
        self.grid.refresh_sequences()
        self._reset_all_views()
        default_layer = MANUAL if MANUAL in case.layers else next(iter(sorted(case.layers)), MANUAL)
        self._refresh_layers(select=default_layer)
        self.status_box.blockSignals(True)
        self.status_box.setCurrentIndex(max(0, self.status_box.findData(case.status)))
        self.status_box.blockSignals(False)
        self.note.blockSignals(True)
        self.note.setPlainText(case.note)
        self.note.blockSignals(False)
        if case.annotator:
            self.annotator.setText(case.annotator)
        self._refresh_history()
        self._refresh_models()
        self._refresh_lesions()
        self._sync_wl_sliders()
        self.setWindowTitle(f"SemiSeg {__version__} — {case.case_id}")

    def save_case(self):
        if self.case is None or not self.dirty:
            return
        try:
            self.case.annotator = self.annotator.text()
            self.case.save()
            self.dirty = False
            self.statusBar().showMessage(f"已儲存 {self.case.case_id}", 3000)
            self.refresh_case_list()
        except Exception as e:
            QMessageBox.warning(self, "儲存失敗", str(e))

    def _autosave(self):
        # never while a worker thread may be adding layers to the case, never in the middle of a brush stroke
        if self.dirty and self._stroke_before is None and not self._job_running:
            self.save_case()

    def mark_dirty(self):
        self.dirty = True

    def closeEvent(self, ev):
        self.save_case()
        super().closeEvent(ev)

    # ================= layers / models
    def _refresh_layers(self, select=None):
        names = [MANUAL] + sorted(n for n in (self.case.layers if self.case else {}) if n != MANUAL)
        cur = select or self.overlay_layer.currentData()
        for box in (self.overlay_layer,):
            box.blockSignals(True)
            box.clear()
            for n in names:
                box.addItem(layer_title(n), n)
            box.setCurrentIndex(max(0, box.findData(cur)))
            box.blockSignals(False)
        self.start_from.clear()
        for n in names:
            if n != MANUAL:
                self.start_from.addItem(layer_title(n), n)
        self._overlay_changed()
        have = self.case is not None and self._lesion_layer() is not None and model_layer("D007") in self.case.layers
        self.merge_btn.setEnabled(bool(have))

    def _refresh_models(self):
        while self.model_layout.count():
            it = self.model_layout.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        tumor = [b for b in self.bundles if b.task == "tumor"]
        if not tumor:
            self.model_layout.addWidget(QLabel(f"找不到模型。請在「檔案 → 設定」指定模型資料夾。\n目前：{self.settings.get('models_dir')}"))
            return
        for b in tumor:
            row = QWidget()
            h = QHBoxLayout(row)
            h.setContentsMargins(0, 0, 0, 0)
            lab = QLabel(f"<b>{b.display_name}</b><br><small>{b.meta.get('description', '')}</small>")
            lab.setWordWrap(True)
            h.addWidget(lab, 1)
            btn = QPushButton("執行")
            missing = b.missing_channels(set(self.case.images)) if self.case else b.channels
            if self.case is None:
                btn.setEnabled(False)
            elif missing:
                btn.setEnabled(False)
                btn.setToolTip(f"缺少序列：{', '.join(missing)}")
                lab.setText(lab.text() + f"<br><span style='color:#c0392b'>缺少：{', '.join(m.upper() for m in missing)}</span>")
            btn.clicked.connect(lambda _c=False, bb=b: self.run_model(bb))
            h.addWidget(btn)
            self.model_layout.addWidget(row)

    def run_model(self, bundle):
        if self.case is None or self._job_running:
            return
        settings = self.settings.inference_settings(self.bundles)
        case = self.case
        self._busy(True, f"{bundle.display_name} 推論中（{settings['device'].upper()}，{settings['threads']} 執行緒）…")
        run_in_thread(self, lambda progress: run_model(case, bundle, self.bundles, settings, progress=progress),
                      on_done=lambda summ: self._model_done(case, bundle, summ), on_error=self._job_failed, on_progress=self._job_progress)

    def _model_done(self, case, bundle, summary):
        self._busy(False, f"{bundle.display_name} 完成：{summary['seconds']} 秒")
        if case is not self.case:
            case.save()
            return
        self.dirty = True
        self.save_case()
        self._refresh_layers(select=model_layer(bundle.name))
        self._refresh_history()
        self.status_box.setCurrentIndex(self.status_box.findData(case.status))
        self._refresh_lesions()

    def start_manual_from_layer(self):
        name = self.start_from.currentData()
        if not self.case or not name:
            return
        man = self.case.ensure_manual()
        if man.any() and QMessageBox.question(self, "取代人工標註", "人工標註已有內容，要以「" + layer_title(name) + "」取代嗎？（可用復原還原）") != QMessageBox.Yes:
            return
        self.undo.push(MANUAL, man, editing.replace_all(man, self.case.layers[name]))
        self.case.log("start_from", layer=name)
        self._after_edit(select=MANUAL)

    def _lesion_layer(self):
        """Layer name of the metastasis model to merge: V2 (acq, default) if run, else V2-ENS."""
        for name in ("V2", "V2-ENS"):
            if self.case is not None and model_layer(name) in self.case.layers:
                return model_layer(name)
        return None

    def merge_models(self):
        c = self.case
        src = self._lesion_layer()
        v2, d7 = (c.layers.get(src) if src else None), c.layers.get(model_layer("D007"))
        if v2 is None or d7 is None:
            return
        merged = v2.copy()
        merged[(merged == 0) & (d7 == SNFH)] = SNFH
        man = c.ensure_manual()
        self.undo.push(MANUAL, man, editing.replace_all(man, merged))
        c.log("start_from", layer=f"merge {src} lesions + D007 edema")
        self._after_edit(select=MANUAL)

    def clear_manual(self):
        if not self.case:
            return
        man = self.case.ensure_manual()
        if man.any() and QMessageBox.question(self, "清空", "確定清空人工標註？（可用復原還原）") == QMessageBox.Yes:
            self.undo.push(MANUAL, man, editing.replace_all(man, np.zeros_like(man)))
            self._after_edit(select=MANUAL)

    # ================= editing
    def set_tool(self, key):
        self.tool = key
        for b in self.tool_group.buttons():
            b.setChecked(b.property("tool") == key)
        if key != "browse" and self.overlay_layer.currentData() != MANUAL and self.case is not None:
            self.case.ensure_manual()
            self._refresh_layers(select=MANUAL)
        for v in self.grid.views:
            v.canvas.setCursor(Qt.CrossCursor if key != "browse" else Qt.ArrowCursor)
        self.statusBar().showMessage(f"工具：{TOOLS[key]}", 2000)

    def set_label(self, code):
        self.label = int(code)
        b = self.label_group.button(int(code))
        if b:
            b.setChecked(True)

    def _constraint(self, view):
        if not self.constrain.isChecked():
            return None
        return (self.case.array(view.seq), self.c_lo.value(), self.c_hi.value())

    def _constraint_from_window(self):
        if self.case is None:
            return
        lo, hi = self.state.get_window(self.grid.active.seq)
        self.c_lo.setValue(lo)
        self.c_hi.setValue(hi)
        self.constrain.setChecked(True)

    def _on_press(self, view, vox, ev):
        if self.case is None:
            return
        self.grid.set_active(view)
        if self.tool == "browse":
            self.state.set_cursor([round(a) for a in vox])
            return
        man = self.case.ensure_manual()
        zyx = [int(round(a)) for a in vox]
        if self.tool in ("brush", "erase"):
            self._stroke_before = man.copy()
            self._dab(view, vox)
        elif self.tool == "fill":
            rec = editing.fill_holes_slice(man, view.plane, zyx[AXIS[view.plane]], self.label)
            self.undo.push(MANUAL, man, rec)
            self._after_edit()
        elif self.tool == "delete":
            rec = editing.delete_component(man, zyx)
            self.undo.push(MANUAL, man, rec)
            self._after_edit()

    def _on_drag(self, view, vox, ev):
        if self._stroke_before is not None:
            self._dab(view, vox)
        elif self.tool == "browse":
            self.state.set_cursor([round(a) for a in vox])

    def _dab(self, view, vox):
        man = self.case.layers[MANUAL]
        value = self.label if self.tool == "brush" else 0
        only = self.label if (self.tool == "erase" and self.erase_only_label.isChecked()) else None
        center = list(vox)
        center[AXIS[view.plane]] = view.index()
        editing.brush(man, center, self.radius.value(), self.case.spacing_zyx, value, plane=view.plane, sphere=self.sphere.isChecked(),
                      constraint=self._constraint(view), only_label=only)
        self.state.changed.emit()

    def _on_release(self):
        if self._stroke_before is None:
            return
        man = self.case.layers[MANUAL]
        diff = np.nonzero(self._stroke_before != man)
        if diff[0].size:
            bb = tuple(slice(int(d.min()), int(d.max()) + 1) for d in diff)
            self.undo._undo.append((MANUAL, bb, self._stroke_before[bb].copy(), man[bb].copy()))
            self.undo._redo.clear()
            self._after_edit()
        self._stroke_before = None

    def _after_edit(self, select=None):
        if self.case.status in ("new", "model_done"):
            self.case.status = "in_progress"
            self.status_box.blockSignals(True)
            self.status_box.setCurrentIndex(self.status_box.findData("in_progress"))
            self.status_box.blockSignals(False)
        self.mark_dirty()
        if select:
            self._refresh_layers(select=select)
        self.state.changed.emit()
        self.lesion_timer.start()

    def do_undo(self):
        if self.case and self.undo.undo(self.case.layers):
            self._after_edit()

    def do_redo(self):
        if self.case and self.undo.redo(self.case.layers):
            self._after_edit()

    # ================= display
    def _overlay_changed(self, *_):
        name = self.overlay_layer.currentData()
        if name:
            self.state.overlay_layer = name
        self.state.changed.emit()
        self.lesion_timer.start()

    def _display_changed(self, *_):
        st = self.state
        st.overlay_on = self.overlay_on.isChecked()
        st.outline = self.outline.isChecked()
        st.opacity = self.opacity.value() / 100.0
        st.crosshair = self.crosshair.isChecked()
        st.label_visible = {k: cb.isChecked() for k, cb in self.label_vis.items()}
        st.changed.emit()

    def _wl_range(self, seq):
        a = self.case.array(seq)
        nz = a[a != 0]
        s = nz[:: max(1, nz.size // 100000)] if nz.size else a.ravel()
        return float(np.percentile(s, 0)), float(np.percentile(s, 100))

    def _sync_wl_sliders(self):
        if self.case is None:
            return
        seq = self.grid.active.seq
        lo, hi = self.state.get_window(seq)
        amin, amax = self._wl_range(seq)
        span = max(amax - amin, 1e-6)
        self.wl_level.setValue(int(((lo + hi) / 2 - amin) / span * 1000))
        self.wl_width.setValue(int((hi - lo) / span * 1000))

    def _wl_sliders(self, *_):
        if self.case is None:
            return
        seq = self.grid.active.seq
        amin, amax = self._wl_range(seq)
        span = max(amax - amin, 1e-6)
        level = amin + self.wl_level.value() / 1000 * span
        width = max(span * 0.002, self.wl_width.value() / 1000 * span)
        self.state.window[seq] = (level - width / 2, level + width / 2)
        self.state.changed.emit()

    def _wl_auto(self):
        if self.case is not None:
            self.state.auto_window(self.grid.active.seq)
            self._sync_wl_sliders()
            self.state.changed.emit()

    # ================= lesions / notes / status
    def _refresh_lesions(self):
        t = self.lesion_table
        if self.case is None:
            t.setRowCount(0)
            return
        name = self.state.overlay_layer
        layer = self.case.layers.get(name)
        prob = None
        if name.startswith("model_"):
            prob = self.case.probs.get(name[6:])
        elif self.case.probs:
            prob = self.case.probs.get(next(iter(sorted(self.case.probs))))
        self._lesions = lesion_table(layer, self.case.spacing_zyx, prob) if layer is not None else []
        self.lesion_src.setText(f"來源圖層：{layer_title(name)}　病灶數：{len(self._lesions)}")
        t.setRowCount(len(self._lesions))
        for i, r in enumerate(self._lesions):
            vals = [i + 1, r["diameter_mm"], r["volume_ml"], r.get("confidence", "—"), f"{r['ncr']}/{r['snfh']}/{r['et']}",
                    ",".join(str(c) for c in r["centre_zyx"])]
            for j, val in enumerate(vals):
                it = QTableWidgetItem(str(val))
                if j == 3 and isinstance(val, float) and val < 0.5:
                    it.setForeground(QColor(200, 60, 40))
                t.setItem(i, j, it)

    def _lesion_clicked(self, row, _col):
        if 0 <= row < len(self._lesions):
            self.state.set_cursor(self._lesions[row]["centre_zyx"])

    def _delete_selected_lesion(self):
        row = self.lesion_table.currentRow()
        if self.case is None or not (0 <= row < len(self._lesions)):
            return
        if self.state.overlay_layer != MANUAL:
            QMessageBox.information(self, "刪除病灶", "請先在「顯示」選擇人工標註圖層（模型結果不會被修改）。")
            return
        man = self.case.layers[MANUAL]
        z, y, x = self._lesions[row]["centre_zyx"]
        sl = self._lesions[row]["bbox"]
        idx = np.argwhere(man[sl[0][0]:sl[0][1], sl[1][0]:sl[1][1], sl[2][0]:sl[2][1]] > 0)
        if idx.size:
            vox = idx[0] + [s[0] for s in sl]
            self.undo.push(MANUAL, man, editing.delete_component(man, vox))
            self._after_edit()

    def _note_changed(self, *_):
        if self.case is None:
            return
        self.case.note = self.note.toPlainText()
        self.case.status = self.status_box.currentData()
        self.case.annotator = self.annotator.text()
        self.settings.set("annotator", self.annotator.text())
        self.mark_dirty()

    def _refresh_history(self):
        if self.case is None:
            return
        lines = []
        for h in self.case.history[-30:]:
            extra = {k: v for k, v in h.items() if k not in ("time", "event")}
            lines.append(f"{h['time']}  {h['event']}  {extra if extra else ''}")
        self.history.setPlainText("\n".join(lines))

    def _on_hover(self, view, vox):
        if self.case is None:
            return
        z, y, x = (int(round(a)) for a in vox)
        val = self.case.array(view.seq)[z, y, x]
        lab = self.case.layers.get(self.state.overlay_layer)
        code = int(lab[z, y, x]) if lab is not None else 0
        name = LABELS[code]["key"] if code in LABELS else "—"
        sz, sy, sx = self.case.spacing_zyx
        self.status_label.setText(f"{view.seq.upper()}  體素 z={z} y={y} x={x}　強度 {val:.1f}　標籤 {name}　"
                                  f"間距 {sx:.2f}×{sy:.2f}×{sz:.2f} mm")

    def _update_status(self):
        pass

    # ================= export / settings / misc
    def export(self):
        if self.case is None and not self.workspace.summaries():
            return
        self.save_case()
        models = sorted(n[6:] for n in (self.case.layers if self.case else {}) if n.startswith("model_"))
        dlg = ExportDialog(models, str(Path(self.workspace.root) / "export"), self)
        if not dlg.exec():
            return
        v = dlg.values()
        ids = [self.case.case_id] if v["scope"] == "current" and self.case else [s["case_id"] for s in self.workspace.summaries() if s["status"] == "done"]
        if not ids:
            QMessageBox.information(self, "匯出", "沒有符合條件的案例。")
            return
        self._busy(True, "匯出中…")

        def job(progress):
            done, errors = [], []
            for i, cid in enumerate(ids):
                progress(f"匯出 {cid}", i / len(ids))
                try:
                    c = self.case if (self.case and cid == self.case.case_id) else self.workspace.load(cid)
                    export_case(c, v["out"], cid, option=v["option"], model_name=v["model"], include_images=v["images"])
                    c.save()
                    done.append(cid)
                except Exception as e:
                    errors.append(f"{cid}: {e}")
            return done, errors

        run_in_thread(self, job, on_done=lambda res: self._exported(res, v["out"]), on_error=self._job_failed, on_progress=self._job_progress)

    def _exported(self, res, out):
        done, errors = res
        self._busy(False, f"已匯出 {len(done)} 個案例到 {out}")
        msg = f"已匯出 {len(done)} 個案例到：\n{out}"
        if errors:
            msg += "\n\n失敗：\n" + "\n".join(errors)
        QMessageBox.information(self, "匯出完成", msg)
        self._refresh_history()

    def open_settings(self):
        dlg = SettingsDialog(self.settings, self)
        if dlg.exec():
            self.bundles = load_bundles(self.settings.get("models_dir"))
            if Path(self.settings.get("workspace")) != self.workspace.root:
                self.save_case()
                self.workspace = Workspace(self.settings.get("workspace"))
                self.refresh_case_list()
            self._refresh_models()

    def install_models(self):
        import zipfile

        from PySide6.QtWidgets import QFileDialog

        files, _ = QFileDialog.getOpenFileNames(self, "選擇模型套件", "", "SemiSeg model (*.zip)")
        if not files:
            return
        dest = Path(self.settings.get("models_dir"))
        dest.mkdir(parents=True, exist_ok=True)
        try:
            for f in files:
                with zipfile.ZipFile(f) as z:
                    for name in z.namelist():  # refuse paths that would escape the models folder
                        if name.startswith(("/", "\\")) or ".." in Path(name).parts:
                            raise ValueError(f"{Path(f).name}: 不安全的路徑 {name}")
                    z.extractall(dest)
        except Exception as e:
            QMessageBox.warning(self, "安裝模型", str(e))
            return
        self.bundles = load_bundles(dest)
        self._refresh_models()
        QMessageBox.information(self, "安裝模型", f"已安裝到 {dest}\n可用模型：{', '.join(b.name for b in self.bundles) or '無'}")

    def show_help(self):
        QMessageBox.information(self, "操作說明", (
            "流程：匯入案例 → 模型分頁執行模型 → 「複製為人工標註」 → 編修 → 填寫備註、狀態設為已完成 → 匯出。\n\n"
            "滑鼠：滾輪換切片；Ctrl＋滾輪縮放；中鍵或 Alt＋左鍵拖曳平移；右鍵拖曳調亮度/對比；左鍵使用目前工具。\n"
            "快捷鍵：V 瀏覽、B 畫筆、E 橡皮擦、F 填洞、D 刪除病灶、1/2/3 標籤、[ ] 畫筆大小、O 遮罩、R 重設視圖、Ctrl+Z/Ctrl+Y 復原/重做。\n\n"
            "標籤（BraTS 2023）：1 NCR 壞死/非強化核心、2 SNFH 水腫、3 ET 強化腫瘤。"))

    def _busy(self, on, msg=""):
        self._job_running = on
        self.run_progress.setVisible(on)
        self.run_progress.setRange(0, 0 if on else 1)
        self.run_msg.setText(msg)
        self.statusBar().showMessage(msg, 0 if on else 8000)

    def _job_progress(self, msg, frac):
        self.run_msg.setText(msg)
        self.statusBar().showMessage(msg)
        if 0 < frac < 1:
            self.run_progress.setRange(0, 100)
            self.run_progress.setValue(int(frac * 100))

    def _job_failed(self, msg):
        self._busy(False, "失敗")
        QMessageBox.warning(self, "錯誤", msg)
