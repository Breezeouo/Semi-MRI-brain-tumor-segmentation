# SemiSeg：半自動腦瘤分割標註系統

**讓模型先標記，人再來修改。** SemiSeg 是一個程式可匯入腦部 MRI，讓 AI 模型自動畫出腫瘤，
並可由操作者在畫面上修改確認，最後匯出 BraTS 2023 格式的標註資料集。

- 支援 **Windows** 與 **macOS**，支援cpu/gpu。
- 輸入 **包含 DICOM 格式之資料夾(一組切面)或 NIfTI 檔**；T1n、T1c、T2w、T2-FLAIR **不必四個都有**，且只有 T1c 也能標註。
- 影像保持**原始解析度**，不會被重新取樣。
- 所有運算都在本機進行，影像不會上傳到任何地方。

> *English: a desktop tool for semi-automatic brain tumour annotation. Load DICOM or NIfTI MRI, let an nnU-Net model
> propose a segmentation on the CPU, correct it, and export a BraTS 2023 dataset at native resolution.*

---

## 快速開始

### 第 1 步：下載安裝程式

到本專案的 [Releases](../../releases/latest) 頁面下載：

| 電腦 | 下載檔案 | 安裝方式 |
|---|---|---|
| Windows 10/11（64 位元） | `SemiSeg-Setup-<版本>-windows-x64.exe` | 執行安裝檔，不需要系統管理員權限 |
| Windows（免安裝） | `SemiSeg-<版本>-windows-x64-portable.zip` | 解壓縮後執行 `SemiSeg.exe` |
| Mac（M1 以後的晶片） | `SemiSeg-<版本>-macos-arm64.dmg` | 打開後把 SemiSeg 拖到「應用程式」 |

第一次開啟時：
- **Windows** 若跳出「Windows 已保護您的電腦」，按「其他資訊 → 仍要執行」。
- **macOS** 若顯示無法打開，請在 Finder 對 SemiSeg 按右鍵 →「打開」。

### 第 2 步：安裝模型（基於nnunet）

模型檔案很大，**在google drive 上**，請向專案負責人索取下列 zip 檔。
在 SemiSeg 中選「檔案 → 安裝模型套件（.zip）…」，可一次選取多個 zip：

| 模型套件 | 大小 | 需要嗎？ | 用途 |
|---|---|---|---|
| `SemiSeg-model-HD-BET.zip` | 123 MB | **必要** | 自動去除顱骨 |
| `SemiSeg-model-V2.zip` | 410 MB | **必要** | 腦轉移瘤（預設模型），只需 T1c序列 |
| `SemiSeg-model-D007.zip` | 123 MB | 建議 | 膠質瘤、腦膜瘤與**水腫**，需要四個序列 |
| `SemiSeg-model-V2-ENS-fold0.zip`＋`SemiSeg-model-V2-ENS-folds1-4.zip` | 2 GB | 選用 | 篩檢用：sensitivity較高、慢約 5 倍 |

### 第 3 步：基本設定

在 SemiSeg 開啟「檔案 → 設定…」，填好以下兩項，其他維持預設即可：

- **標註者名稱**：會寫進每個案例的紀錄。
- **存檔資料夾**：所有案例與標註存放的位置（預設為 `家目錄/SemiSeg/workspace`），建議放在有備份的磁碟。

---

## 範例：如何標註一位腦轉移病人

> **情境**：一位疑似腦轉移的病人，MRI 只做了 **T1c（打顯影劑的 T1）** 和 **T2-FLAIR**，
> 檔案是從 PACS 匯出的 DICOM 資料夾 `D:\MRI\patient_A\`。目標是完成這位病人的腫瘤標註並匯出。

### 1. 匯入影像

「檔案 → 匯入案例…」（或 `Ctrl+I`）→「加入 DICOM 資料夾…」→ 選擇 `D:\MRI\patient_A`。

表格會列出找到的每個序列，SemiSeg 依序列名稱與掃描參數自動判斷種類，例如：

| 描述 | 指定為 | 說明 |
|---|---|---|
| AX T1 SE +C | `T1C  T1 post-contrast` | 自動判斷正確 |
| AX T2 FLAIR | `T2F  T2 FLAIR` | 自動判斷正確 |
| 3-PLANE LOC | `不使用` | 定位片，不需要 |

**黃色的列**代表程式不確定，請看「描述」欄後手動改正「指定為」。確認後按「建立案例」，
這位病人會出現在左側「案例清單」，編號為 `CASE-00001-000`。原始檔名與病人資訊不會出現在匯出結果中。
ps. 不同序列的align可能不準，先請看t1c 序列的標記結果為主; coronal and sagittal view 重組解析度很差; 注意案例編號，若有重複會導致無法輸入

### 2. 讓模型先畫

右側「模型」分頁會列出可用的模型：

- **V2**：可以執行（只需要 T1c）→ 按「執行」。
- **D007**：顯示「缺少：T1N, T2W」而無法執行。這是正常的，因為這位病人沒有這兩個序列。

V2 在 CPU 上約需數分鐘，狀態列會顯示進度。完成後影像上會出現彩色遮罩：
**紅色＝壞死／非強化核心（1）**、**黃色＝強化腫瘤（3）**。

### 3. 以模型結果為基礎標記

在「模型」分頁的「建立人工標註起點」選擇「模型 V2」→ 按「複製為人工標註」。
之後的修改只會改到「人工標註」，模型的原始結果會保留，隨時可以比對。

### 4. 逐顆檢查病灶

打開「病灶」分頁：表格列出每顆病灶的直徑、體積與**模型信心**，點一下就會跳到該病灶。
**信心以紅字顯示（低於 0.5）的要特別確認**，常見是血管或雜訊被誤判。

### 5. 修改

到「編修」分頁，或直接用快捷鍵：

| 想做的事 | 操作 |
|---|---|
| 刪掉一顆誤判的病灶 | 按 `D`，再點該病灶 |
| 補畫漏掉的部分 | 按 `B`（畫筆），按 `3` 選強化腫瘤，在影像上塗 |
| 擦掉多畫的部分 | 按 `E`（橡皮擦） |
| 調整畫筆大小 | `[` 縮小、`]` 放大 |
| 畫錯了 | `Ctrl+Z` 復原 |
| 換切片／放大 | 滑鼠滾輪／`Ctrl`＋滾輪 |

小技巧：
- 在「編修」分頁勾選「只塗在亮度範圍內」，畫筆只會塗到夠亮的地方，沿著強化邊緣描繪更容易。
- 在「顯示」分頁把版面改成 1×2，一格放 T1c、一格放 FLAIR，方便對照。放大或拖曳任一格時，另一格會同步移動，兩個序列保持對齊。

### 6. 寫備註、標記完成

在「備註」分頁輸入例如「右頂葉 2 mm 病灶不確定，請醫師確認」，並把「狀態」改為「已完成」。
程式每 60 秒會自動存檔，也可以按「儲存」。

### 7. 匯出

「檔案 → 匯出 BraTS…」（或 `Ctrl+E`）→「分割來源」選「人工標註」→ 範圍選「目前案例」→ 匯出。
結果會放在工作區的 `export` 資料夾：

```
export/
└── CASE-00001-000/
    ├── CASE-00001-000-t1c.nii.gz          T1c 影像（原始解析度）
    ├── CASE-00001-000-t2f.nii.gz          T2-FLAIR 影像（已對齊到 T1c）
    ├── CASE-00001-000-seg.nii.gz          你修改後的標註
    └── CASE-00001-000-annotation.json     備註、標註者、使用的模型、人工與模型的一致度
```

**完成！** 之後每位病人重複步驟 1–6，最後匯出時選「所有『已完成』案例」，就能一次得到整個資料集。

---

## 該用哪個模型？

| 情況 | 建議 |
|---|---|
| 腦轉移瘤，一般標註 | **V2**（預設）：找到的病灶數與假病灶數最平衡 |
| 擔心漏掉很小的病灶 | 先跑 V2，再加跑 **V2-ENS** 比對，但要多刪一些假病灶 |
| 膠質瘤、腦膜瘤，或需要標出**水腫** | **D007**（需要 T1n、T1c、T2w、T2-FLAIR 四個序列） |
| 腦轉移瘤，也想標水腫 | V2 與 D007 都執行後，按「合併：V2 病灶 ＋ D007 水腫 → 人工標註」 |

標籤採 BraTS 2023 規則：

| 標籤值 | 名稱 | 畫面顏色 |
|---|---|---|
| 1 | NCR：壞死／非強化核心 | 紅 |
| 2 | SNFH：水腫 | 綠 |
| 3 | ET：強化腫瘤 | 黃 |

---

## 常見問題

**模型跑很久？**
CPU 上需要數分鐘是正常的。請確認「設定」中「推論速度」為「快速」、TTA 沒有勾選，並優先使用 V2 而非 V2-ENS。

**模型按鈕不能按？**
按鈕下方會寫缺少哪些序列。D007 需要四個序列；只有 T1c 時請用 V2。

**模型結果明顯偏掉？**
先檢查匯入時「指定為」是否正確，例如把沒打顯影劑的 T1 誤當成 T1c。

**找不到模型？**
「檔案 → 設定…」中的「模型資料夾」要指向放模型的位置；用「安裝模型套件」安裝的會自動放對。

**會不會外流病人資料？**
匯出檔案只有案例編號，沒有姓名、病歷號或 DICOM 病人欄位。
編號與原始資料的對照表 `id_map_LOCAL_ONLY.csv` 只存在工作區中，請勿外流。

完整操作說明（所有快捷鍵、工具與設定）請見 **[操作手冊](docs/USER_GUIDE_zh-TW.md)**。

---

## 給開發者

<details>
<summary>從原始碼執行、測試與打包</summary>

```bash
python -m venv .venv && source .venv/bin/activate                  # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # macOS: pip install torch
pip install -r requirements.txt pytest
python -m pytest -q tests              # 單元測試
python -m semiseg                      # 開啟程式
python -m semiseg --selftest models    # 檢查安裝與模型
```

- 打包：`pyinstaller packaging/semiseg.spec --noconfirm`；Windows 安裝檔由 `packaging/windows/semiseg.iss`（Inno Setup）產生。
- 發佈：推送 `v*` 標籤後，GitHub Actions 會測試並建置 Windows 與 macOS 版本，兩者都成功才發佈到 Releases。
- 模型套件：`tools/export_model_bundle.py` 把 nnU-Net 訓練結果轉成套件，`tools/package_models.py` 打包成 zip。
- 文件：[架構說明](docs/ARCHITECTURE.md)、[模型說明](docs/MODELS.md)。

</details>

---

## 授權與注意事項

- 程式碼採 MIT 授權（見 [LICENSE](LICENSE)）；模型權重另受其訓練資料的使用條款約束，見 [docs/MODELS.md](docs/MODELS.md)。
- **僅供研究與資料集建置使用，不是醫療器材。** 模型輸出必須由人員確認。
