"""Run slow work (import, registration, inference, export) off the GUI thread."""
from __future__ import annotations

import traceback

from PySide6.QtCore import QObject, QThread, Signal


class _Worker(QObject):
    progress = Signal(str, float)
    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, fn, *args, **kw):
        super().__init__()
        self.fn, self.args, self.kw = fn, args, kw

    def run(self):
        try:
            res = self.fn(*self.args, progress=lambda m, f: self.progress.emit(str(m), float(f)), **self.kw)
            self.finished.emit(res)
        except Exception as e:  # report every failure to the user instead of crashing the GUI
            self.failed.emit(f"{e}\n\n{traceback.format_exc(limit=6)}")


def run_in_thread(owner, fn, *args, on_done=None, on_error=None, on_progress=None, **kw):
    """Start ``fn(*args, progress=cb, **kw)`` in a QThread; callbacks run on the GUI thread."""
    thread = QThread(owner)
    worker = _Worker(fn, *args, **kw)
    worker.moveToThread(thread)
    thread.started.connect(worker.run)
    if on_progress:
        worker.progress.connect(on_progress)
    if on_done:
        worker.finished.connect(on_done)
    if on_error:
        worker.failed.connect(on_error)
    worker.finished.connect(thread.quit)
    worker.failed.connect(thread.quit)
    thread.finished.connect(worker.deleteLater)
    thread.finished.connect(thread.deleteLater)
    owner._threads = getattr(owner, "_threads", []) + [(thread, worker)]
    thread.start()
    return thread
