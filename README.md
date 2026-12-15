# SemiSeg：半自動腦瘤分割標註系統

技術人員在 nnU-Net 模型的協助下完成腦瘤 MRI 標註，輸出 BraTS 2023 格式的資料集。
桌面程式，可安裝於 **Windows** 與 **macOS**，模型推論在本機 **CPU** 上即可執行。

*Semi-automatic brain-tumour annotation: load DICOM/NIfTI MRI (any subset of T1n/T1c/T2w/T2-FLAIR), let an nnU-Net
model propose a segmentation on the CPU, correct it, add a case note, and export in BraTS 2023 layout at the native
resolution of the reference sequence. Windows and macOS installers are built by GitHub Actions.*

## 功能

| 項目 | 內容 |
|---|---|
| 輸入 | DICOM 資料夾或 NIfTI 檔（.nii / .nii.gz），T1n、T1c、T2w、T2-FLAIR 任意組合（不需四個齊全）；可同時匯入既有的標籤檔 |
| 序列辨識 | DICOM 依序列描述與 TR/TE/TI 自動判斷，不確定者標黃色請人工確認；NIfTI 依檔名（BraTS 2021/2023、nnU-Net 命名） |
| 尺度 | 以參考序列（T1c 優先）的**原始網格與解析度**為準，不重新取樣到 1 mm；其他序列剛體對位後重取樣到該網格 |
| 檢視器 | 1×1、1×2、2×1、2×2 版面；每格可選序列與切面（軸狀／冠狀／矢狀）；滾輪換切片、縮放、平移、亮度對比；十字線同步；遮罩開關、透明度、輪廓模式、各標籤顯示切換 |
| 模型 | **D007**（BraTS 膠質瘤＋腦膜瘤，需四序列，輸出 NCR/SNFH/ET）與 **V2**（腦轉移，預設 acq_f0 模型，只需 T1c，輸出 NCR/ET），另可選 **V2-ENS**（五折集成，篩檢用）；未去顱骨的影像自動以 HD-BET 去顱骨 |
| 人工標註 | 以模型結果為起點修改：2D/3D 畫筆、橡皮擦、亮度範圍限制、填洞、點選刪除整顆病灶、復原/重做、自動存檔；病灶清單附模型信心 |
| 注釋 | 案例層級文字備註、狀態（未處理／模型完成／標註中／已完成）、標註者 |
| 輸出 | BraTS 2023 格式：`<ID>-t1n/t1c/t2w/t2f.nii.gz`、`<ID>-seg.nii.gz`，可選「模型」「人工」或「兩者」，另附 `<ID>-annotation.json`（備註、模型紀錄、人工與模型一致度）；不輸出病人識別資訊 |

標籤（BraTS 2023）：`1` NCR 壞死／非強化核心、`2` SNFH 水腫、`3` ET 強化腫瘤。

## 安裝

1. 從 [Releases](../../releases) 下載安裝檔：Windows `SemiSeg-Setup-…-windows-x64.exe`，macOS (Apple Silicon) `SemiSeg-…-macos-arm64.dmg`。
2. 取得模型套件（`HD-BET`、`D007`、`V2` 三個資料夾，`V2-ENS` 可選；權重不放在 git 中，也不在 Releases 中），放到 `models` 資料夾，或在程式的「檔案 → 設定」指定位置。
3. 第一次開啟：Windows 若出現 SmartScreen，按「其他資訊 → 仍要執行」；macOS 請在 Finder 對 SemiSeg 按右鍵 →「打開」。

詳細操作見 [docs/USER_GUIDE_zh-TW.md](docs/USER_GUIDE_zh-TW.md)。

## 從原始碼執行（開發者）

```bash
python -m venv .venv && source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # macOS: pip install torch
pip install -r requirements.txt pytest
python -m pytest -q tests
python -m semiseg                     # 開啟程式
python -m semiseg --selftest models   # 檢查安裝與模型
```

打包：`pyinstaller packaging/semiseg.spec --noconfirm`（Windows 再以 `packaging/windows/semiseg.iss` 產生安裝檔）。
推送 `v*` 標籤時，GitHub Actions 會自動建置 Windows 與 macOS 版本並發佈到 Releases。

架構與模型格式：[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)、[docs/MODELS.md](docs/MODELS.md)。

## 授權與注意

程式碼採 MIT 授權（見 LICENSE）；模型權重另有其訓練資料的使用條款，見 [docs/MODELS.md](docs/MODELS.md)。
僅供研究與資料集建置使用，不是醫療器材，模型輸出必須由人員確認。
