"""Application settings (stored with QSettings: registry on Windows, plist on macOS) and their dialog."""
from __future__ import annotations

import os
import sys
from pathlib import Path

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout, QLineEdit,
                               QPushButton, QSpinBox, QWidget)

from semiseg.inference.bundle import best_device


def app_dir() -> Path:
    """Folder of the running program (PyInstaller bundle or source checkout)."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]


def default_models_dir() -> str:
    for cand in (app_dir() / "models", app_dir().parent / "Resources" / "models", Path.home() / "SemiSeg" / "models"):
        if cand.exists():
            return str(cand)
    return str(Path.home() / "SemiSeg" / "models")


class AppSettings:
    DEFAULTS = {
        "models_dir": None, "workspace": str(Path.home() / "SemiSeg" / "workspace"), "annotator": "",
        "threads": max(1, (os.cpu_count() or 2)), "device": "auto", "speed": "fast", "tta": False,
        "v2_all_folds": False, "skull_strip": "auto", "register": True, "autosave_s": 60,
    }

    def __init__(self):
        self.q = QSettings("SemiSeg", "SemiSeg")

    def get(self, key):
        default = self.DEFAULTS[key]
        if key == "models_dir" and default is None:
            default = default_models_dir()
        v = self.q.value(key, default)
        if isinstance(default, bool):
            return v in (True, "true", "1", 1)
        if isinstance(default, int) and not isinstance(default, bool):
            try:
                return int(v)
            except (TypeError, ValueError):
                return default
        return v

    def set(self, key, value):
        self.q.setValue(key, value)

    def inference_settings(self, bundles) -> dict:
        dev = self.get("device")
        dev = best_device() if dev == "auto" else dev
        folds = {}
        for b in bundles:
            if b.name == "V2" and self.get("v2_all_folds"):
                folds[b.name] = b.folds
        return {"threads": self.get("threads"), "device": dev, "tta": self.get("tta"), "skull_strip": self.get("skull_strip"),
                "tile_step": 0.75 if self.get("speed") == "fast" else 0.5, "folds": folds}


class SettingsDialog(QDialog):
    def __init__(self, settings: AppSettings, parent=None):
        super().__init__(parent)
        self.setWindowTitle("設定")
        self.s = settings
        form = QFormLayout(self)
        self.models = QLineEdit(settings.get("models_dir"))
        self.workspace = QLineEdit(settings.get("workspace"))
        form.addRow("模型資料夾", self._with_browse(self.models))
        form.addRow("工作區資料夾", self._with_browse(self.workspace))
        self.annotator = QLineEdit(settings.get("annotator"))
        form.addRow("標註者名稱", self.annotator)
        self.threads = QSpinBox()
        self.threads.setRange(1, max(64, os.cpu_count() or 1))
        self.threads.setValue(settings.get("threads"))
        form.addRow("CPU 執行緒數", self.threads)
        self.device = QComboBox()
        for label, val in (("自動（有 NVIDIA GPU 時使用 GPU，否則 CPU）", "auto"), ("CPU", "cpu"), ("NVIDIA GPU (CUDA)", "cuda"),
                           ("Apple GPU (MPS，實驗性)", "mps")):
            self.device.addItem(label, val)
        self.device.setCurrentIndex(max(0, self.device.findData(settings.get("device"))))
        form.addRow("運算裝置", self.device)
        self.speed = QComboBox()
        self.speed.addItem("快速（CPU 建議，滑動視窗重疊 25%）", "fast")
        self.speed.addItem("標準（nnU-Net 預設，重疊 50%，約慢一倍）", "standard")
        self.speed.setCurrentIndex(max(0, self.speed.findData(settings.get("speed"))))
        form.addRow("推論速度", self.speed)
        self.tta = QCheckBox("鏡像測試時增強 TTA（較準但 CPU 上慢約 8 倍）")
        self.tta.setChecked(settings.get("tta"))
        form.addRow("", self.tta)
        self.v2all = QCheckBox("V2 使用全部 5 個 fold（較穩定但慢 5 倍）")
        self.v2all.setChecked(settings.get("v2_all_folds"))
        form.addRow("", self.v2all)
        self.skull = QComboBox()
        for label, val in (("自動判斷（背景為 0 視為已去顱骨）", "auto"), ("一律執行 HD-BET", "always"), ("不執行", "never")):
            self.skull.addItem(label, val)
        self.skull.setCurrentIndex(max(0, self.skull.findData(settings.get("skull_strip"))))
        form.addRow("去顱骨", self.skull)
        self.register = QCheckBox("匯入時將其他序列剛體對位到參考序列")
        self.register.setChecked(settings.get("register"))
        form.addRow("對位", self.register)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        form.addRow(bb)

    def _with_browse(self, edit: QLineEdit) -> QWidget:
        w = QWidget()
        h = QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(edit, 1)
        b = QPushButton("瀏覽…")
        b.clicked.connect(lambda: (lambda d: d and edit.setText(d))(QFileDialog.getExistingDirectory(self, "選擇資料夾", edit.text())))
        h.addWidget(b)
        return w

    def accept(self):
        s = self.s
        s.set("models_dir", self.models.text())
        s.set("workspace", self.workspace.text())
        s.set("annotator", self.annotator.text())
        s.set("threads", self.threads.value())
        s.set("device", self.device.currentData())
        s.set("speed", self.speed.currentData())
        s.set("tta", self.tta.isChecked())
        s.set("v2_all_folds", self.v2all.isChecked())
        s.set("skull_strip", self.skull.currentData())
        s.set("register", self.register.isChecked())
        super().accept()
