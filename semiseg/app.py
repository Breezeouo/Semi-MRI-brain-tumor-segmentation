"""Program entry point."""
from __future__ import annotations

import multiprocessing
import sys


def selftest(models_dir: str | None = None) -> int:
    """Check an installed copy: nnU-Net class discovery (fails in a badly frozen build) and, if given, one model run."""
    import os
    from os.path import join

    import nnunetv2
    import numpy as np
    from nnunetv2.utilities.find_class_by_name import recursive_find_python_class

    for folder, cls, mod in (("preprocessing", "DefaultPreprocessor", "nnunetv2.preprocessing"),
                             ("utilities", "LabelManager", "nnunetv2.utilities")):
        found = recursive_find_python_class(join(nnunetv2.__path__[0], folder), cls, mod)
        print(f"[selftest] {cls}: {'ok' if found else 'NOT FOUND'}")
        if not found:
            return 1
    if models_dir:
        from semiseg.inference.bundle import load_bundles

        bundles = load_bundles(models_dir)
        print(f"[selftest] bundles: {[b.name for b in bundles]}")
        small = next((b for b in bundles if b.task == "brainmask"), bundles[0] if bundles else None)
        if small is not None:
            pred = small.build_predictor(threads=os.cpu_count(), tile_step=1.0)
            x = np.random.default_rng(0).normal(100, 20, (len(small.channels), 48, 96, 96)).astype(np.float32)
            seg = pred.predict_single_npy_array(x, {"spacing": [1.0, 1.0, 1.0]}, None, None, False)
            print(f"[selftest] {small.name} ran on a synthetic volume: output {np.asarray(seg).shape}")
    print("[selftest] passed")
    return 0


def main(argv=None):
    multiprocessing.freeze_support()  # needed by PyInstaller builds on Windows (nnU-Net may spawn workers)
    args = sys.argv[1:] if argv is None else argv[1:]
    if args and args[0] == "--selftest":
        return selftest(args[1] if len(args) > 1 else None)
    from PySide6.QtWidgets import QApplication

    from semiseg.ui.main_window import MainWindow

    app = QApplication(sys.argv if argv is None else argv)
    paths = [a for a in args if not a.startswith('-')]
    app.setApplicationName("SemiSeg")
    app.setOrganizationName("SemiSeg")
    app.setStyle("Fusion")
    from PySide6.QtCore import QLibraryInfo, QLocale, QTranslator

    tr = QTranslator(app)  # Qt's own dialogs and buttons (OK/Cancel, file dialogs) in Traditional Chinese
    if tr.load(QLocale(QLocale.Chinese, QLocale.Taiwan), "qtbase", "_", QLibraryInfo.path(QLibraryInfo.TranslationsPath)):
        app.installTranslator(tr)
    w = MainWindow()
    w.show()
    if paths:  # e.g. a folder dropped on the program icon
        w.import_case(paths)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
