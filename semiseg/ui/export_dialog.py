"""Export options: which segmentation, which cases, where."""
from __future__ import annotations

from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout,
                               QLineEdit, QPushButton, QRadioButton, QVBoxLayout, QWidget)

from semiseg.io.export import OPTION_BOTH, OPTION_MANUAL, OPTION_MODEL


class ExportDialog(QDialog):
    def __init__(self, models: list[str], default_dir: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle("匯出 BraTS 2023 格式")
        form = QFormLayout(self)
        self.out = QLineEdit(default_dir)
        w = QWidget()
        h = QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(self.out, 1)
        b = QPushButton("瀏覽…")
        b.clicked.connect(lambda: (lambda d: d and self.out.setText(d))(QFileDialog.getExistingDirectory(self, "輸出資料夾", self.out.text())))
        h.addWidget(b)
        form.addRow("輸出資料夾", w)
        box = QWidget()
        v = QVBoxLayout(box)
        v.setContentsMargins(0, 0, 0, 0)
        self.group = QButtonGroup(self)
        self.r_manual = QRadioButton("人工標註（-seg.nii.gz = 修改後的結果）")
        self.r_model = QRadioButton("模型結果（-seg.nii.gz = 模型原始輸出）")
        self.r_both = QRadioButton("兩者（-seg.nii.gz = 人工；另存 -seg_model-<模型>.nii.gz）")
        for i, r in enumerate((self.r_manual, self.r_model, self.r_both)):
            self.group.addButton(r, i)
            v.addWidget(r)
        self.r_both.setChecked(True)
        form.addRow("分割來源", box)
        self.model = QComboBox()
        for m in models:
            self.model.addItem(m)
        form.addRow("模型（選「模型結果」時）", self.model)
        self.images = QCheckBox("同時輸出影像（-t1n/-t1c/-t2w/-t2f）")
        self.images.setChecked(True)
        form.addRow("", self.images)
        self.scope = QComboBox()
        self.scope.addItem("目前案例", "current")
        self.scope.addItem("所有「已完成」案例", "done")
        form.addRow("範圍", self.scope)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText("匯出")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        form.addRow(bb)

    def values(self) -> dict:
        option = {0: OPTION_MANUAL, 1: OPTION_MODEL, 2: OPTION_BOTH}[self.group.checkedId()]
        return {"out": self.out.text(), "option": option, "model": self.model.currentText() or None,
                "images": self.images.isChecked(), "scope": self.scope.currentData()}
