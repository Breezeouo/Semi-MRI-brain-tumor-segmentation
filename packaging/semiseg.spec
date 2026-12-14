# PyInstaller spec for SemiSeg (Windows / macOS / Linux). Build from the repository root:
#     pyinstaller packaging/semiseg.spec --noconfirm
# nnU-Net finds its preprocessing / resampling / label classes by walking its own source folders,
# so nnunetv2 (and the architecture package) are shipped as plain .py files, not inside the PYZ archive.
import sys
from PyInstaller.utils.hooks import collect_all, collect_submodules

block_cipher = None
datas, binaries, hiddenimports = [], [], []
for pkg in ("nnunetv2", "dynamic_network_architectures", "batchgenerators", "acvl_utils", "SimpleITK", "pydicom"):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h
hiddenimports += collect_submodules("scipy.ndimage") + ["scipy.special._cdflib"]

a = Analysis(
    ["../semiseg/__main__.py"],
    pathex=[".."],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=["tkinter", "matplotlib.tests", "IPython", "jupyter", "notebook", "pytest"],
    module_collection_mode={"nnunetv2": "py", "dynamic_network_architectures": "py"},
    noarchive=False,
)
pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="SemiSeg", console=False, disable_windowed_traceback=False,
          icon=None)
console_exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="SemiSeg-cli", console=True)
coll = COLLECT(exe, console_exe, a.binaries, a.zipfiles, a.datas, strip=False, upx=False, name="SemiSeg")
if sys.platform == "darwin":
    app = BUNDLE(coll, name="SemiSeg.app", bundle_identifier="org.semiseg.app",
                 info_plist={"NSHighResolutionCapable": True, "CFBundleShortVersionString": "0.1.0"})
