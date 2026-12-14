"""Import an examination: pick files/folders, confirm which series is which sequence."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QHBoxLayout, QHeaderView, QLabel,
                               QLineEdit, QMessageBox, QProgressBar, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout)

from semiseg.io.loader import discover
from semiseg.io.sequences import SEQUENCE_NAMES, SEQUENCES
from semiseg.ui.workers import run_in_thread

CHOICES = [("不使用", None)] + [(f"{s.upper()}  {SEQUENCE_NAMES[s]}", s) for s in SEQUENCES] + [("標籤 (segmentation)", "label")]


class ImportDialog(QDialog):
    def __init__(self, next_id: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle("匯入案例")
        self.resize(1000, 520)
        self.sources = []
        v = QVBoxLayout(self)
        row = QHBoxLayout()
        b1 = QPushButton("加入 DICOM 資料夾…")
        b2 = QPushButton("加入 NIfTI 檔案…")
        b3 = QPushButton("加入資料夾（BraTS / NIfTI）…")
        b4 = QPushButton("清除")
        for b in (b1, b2, b3, b4):
            row.addWidget(b)
        row.addStretch(1)
        v.addLayout(row)
        b1.clicked.connect(self._add_dicom)
        b2.clicked.connect(self._add_nifti)
        b3.clicked.connect(self._add_dicom)
        b4.clicked.connect(self._clear)
        v.addWidget(QLabel("每個序列最多指定一次；黃色列表示自動判斷不確定，請確認。不需要四個序列齊全：只有 T1c 也可以。"))
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["類型", "描述", "自動判斷", "原因", "指定為"])
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        self.table.setSelectionMode(QAbstractItemView.NoSelection)
        v.addWidget(self.table, 1)
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        v.addWidget(self.progress)
        idrow = QHBoxLayout()
        idrow.addWidget(QLabel("案例 ID"))
        self.case_id = QLineEdit(next_id)
        idrow.addWidget(self.case_id)
        idrow.addStretch(1)
        v.addLayout(idrow)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.button(QDialogButtonBox.Ok).setText("建立案例")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        v.addWidget(self.buttons)

    # ---- adding inputs
    def _add_dicom(self):
        d = QFileDialog.getExistingDirectory(self, "選擇資料夾")
        if d:
            self._discover([d])

    def _add_nifti(self):
        files, _ = QFileDialog.getOpenFileNames(self, "選擇 NIfTI 檔案", "", "NIfTI (*.nii *.nii.gz)")
        if files:
            self._discover(files)

    def add_paths(self, paths):
        self._discover(paths)

    def _discover(self, paths):
        self.progress.setVisible(True)
        self.progress.setRange(0, 0)
        self.buttons.setEnabled(False)
        run_in_thread(self, lambda progress: discover(paths, progress=lambda i, n: progress(f"{i}/{n}", i / max(n, 1))),
                      on_done=self._discovered, on_error=self._failed)

    def _discovered(self, sources):
        self.progress.setVisible(False)
        self.buttons.setEnabled(True)
        taken = {s.seq for s in self.sources if s.seq}
        for s in sources:
            if s.seq in taken:
                s.seq = None
            taken.add(s.seq)
        self.sources += sources
        self._fill()
        if not sources:
            QMessageBox.information(self, "匯入", "沒有找到可讀取的 DICOM 序列或 NIfTI 檔案。")

    def _failed(self, msg):
        self.progress.setVisible(False)
        self.buttons.setEnabled(True)
        QMessageBox.warning(self, "讀取失敗", msg)

    def _clear(self):
        self.sources = []
        self._fill()

    def _fill(self):
        t = self.table
        t.setRowCount(len(self.sources))
        for i, s in enumerate(self.sources):
            auto = s.auto or {}
            items = [s.kind.upper(), s.description, f'{auto.get("label", "")}  ({auto.get("confidence", 0):.2f})', auto.get("reason", "")]
            for j, txt in enumerate(items):
                it = QTableWidgetItem(str(txt))
                it.setFlags(it.flags() & ~Qt.ItemIsEditable)
                if auto.get("needs_review"):
                    it.setBackground(QColor(255, 243, 190))
                    it.setForeground(QColor(30, 30, 30))
                t.setItem(i, j, it)
            box = QComboBox()
            for label, val in CHOICES:
                box.addItem(label, val)
            cur = "label" if s.is_label else s.seq
            box.setCurrentIndex(max(0, box.findData(cur)))
            box.currentIndexChanged.connect(lambda _i, row=i, b=box: self._assign(row, b.currentData()))
            t.setCellWidget(i, 4, box)
        t.resizeColumnToContents(0)
        t.resizeColumnToContents(2)
        t.setColumnWidth(4, 210)

    def _assign(self, row, val):
        s = self.sources[row]
        if val == "label":
            s.is_label, s.seq = True, None
        else:
            s.is_label = False
            if val is not None:
                for other in self.sources:  # a sequence can be used once: unassign the previous holder
                    if other is not s and other.seq == val:
                        other.seq = None
            s.seq = val
        self._fill()

    def accept(self):
        if not any(s.seq for s in self.sources if not s.is_label):
            QMessageBox.warning(self, "匯入", "請至少指定一個影像序列。")
            return
        if not self.case_id.text().strip():
            QMessageBox.warning(self, "匯入", "請輸入案例 ID。")
            return
        super().accept()
