# NBA 投籃動作分析系統（NBA Shooting Motion Analysis）

本專題透過 **MediaPipe Pose Landmarker Heavy** 擷取投籃影片的 2D 骨架關鍵點，並結合 **DTW V2（動態時間規整）** 與 **輕量級 6D 2D GRU 神經網路** 建立雙模型分析系統，整合於 **Gradio** 互動介面中，將使用者上傳的投籃影片與五位 NBA 球星進行多維度動作比對：

- **Stephen Curry**（Curry）
- **Klay Thompson**（Klay）
- **Jayson Tatum**（Tatum）
- **Kevin Durant**（KD）
- **Anthony Edwards**（Ant / AE）

---

## 系統架構與雙模型設計

本系統採用雙模型平行輸出架構，兼具「局部動作可解釋性」與「多樣本整體表徵」：

| 比較項目 | DTW V2（可解釋局部對齊） | 6D 2D GRU（整體表徵與檢索） |
| :--- | :--- | :--- |
| **核心方法** | 動態時間規整時序對齊 | 單層 `ShotGRU`（隱藏層 32 維，共 4,005 參數） |
| **比對基準** | 五位球星各自的標準參考片段 | 訓練集多段影片建立之 L2 正規化向量庫（`gallery_emb`） |
| **需要訓練** | 否（免訓練，直接比對參考檔） | 是（部署時僅需載入 `best_gru_6d.pt`） |
| **主要優勢** | 可將誤差拆解至「四個投籃階段 × 六個特徵」進行檢視，直覺好解釋 | 能吸收同一球星多段影片的整體動作分布，CPU 推論極快 |
| **輸出指標** | 五球星 DTW 距離排序與分階段誤差 | Cosine 距離排序（主指標）＋ Softmax 分類機率（輔指標） |

### 共用 6 維 2D 動作特徵

兩個模型共用完全相同的 6 維特徵欄位與順序，避免推論階段欄位錯置：

1. `right_elbow_angle`（右肘關節角度）
2. `right_shoulder_angle`（右肩關節角度）
3. `right_knee_angle`（右膝關節角度）
4. `right_wrist_x`（右手腕 X 座標）
5. `right_wrist_y`（右手腕 Y 座標）
6. `torso_tilt`（軀幹傾角）

---

## 專案目錄結構

本 Repository 僅收錄核心程式碼與正式部署權重；大型影片、MediaPipe 模型檔與 DTW 參考骨架資料則存放於 Google Drive（見下方執行說明）。

```text
.
├── README.md
├── 01_data_prep/
│   └── NBA_pose_pipeline_整理工作版.ipynb      # 影片骨架擷取與 6D 特徵前處理
├── 02_gru_model/
│   ├── NBA_GRU_6D_Training.ipynb              # 6D GRU 模型訓練、驗證與匯出
│   └── best_gru_6d.pt                         # 正式部署權重（內含 mu/sd 與 gallery_emb）
└── 03_app/
    ├── NBA_DTW_App_五球星整合版.ipynb          # DTW V2 與 Gradio 完整程式碼
    └── NBA_DTW_App_五球星一鍵啟動版.ipynb      # 啟動雙模型 Gradio 介面之主程式
```

> **說明**：
> - `best_gru_6d.pt` 不可更改檔名，以免載入失敗。
> - 若欲檢視或追蹤早期的 3D 角速度實驗分支（`gru_release_v2`），該分支未被最終系統採用，亦未收錄於本 Repository。
> - 若檔案大小超過 GitHub 網頁上傳限制，請於上方雲端連結中取得 `best_gru_6d.pt`。

---

## 線上執行與資料集（Google Drive）

本系統的 DTW V2 參考骨架資料、MediaPipe 偵測模型與完整執行環境均存放於 Google Drive。若欲親自執行本專案，請透過以下連結取得完整檔案：

- **完整執行資料夾（唯讀共用）**：[Google Drive - NBA_Project 共用連結]([<請貼上你的 Google Drive 唯讀共用連結>](https://drive.google.com/drive/folders/136wuNVAIyymCmzwYMECMlheJXArBzsj4?usp=sharing))
- **內含必要檔案**：
  - `NBA_Project/Models/pose_landmarker_heavy.task`（MediaPipe 骨架偵測模型）
  - 六個球星參考資料夾：`Features_curry_6d`、`Phase_Analysis`、`Klay_Thompson_Project`、`Jayson_Tatum_Project`、`Kevin_Durant_Project`、`Anthony_Edwards_Project`
  - `NBA_Project/App_Results/`（分析結果輸出資料夾）
  - `best_gru_6d.pt`（6D 2D GRU 正式部署權重）

### 在 Google Colab 啟動雙模型系統

1. 開啟上方 Google Drive 連結，將 `NBA_Project` **複製一份至您個人「我的雲端硬碟」最上層**（實際路徑需為 `/content/drive/MyDrive/NBA_Project`）。
   > 提醒：若僅使用「新增捷徑至雲端硬碟」且維持唯讀檢視權限，Gradio App 寫入分析結果至 `App_Results/` 時可能因權限不足而失敗，因此建議建立副本至個人雲端硬碟後再執行。
2. 確認 `best_gru_6d.pt` 的擺放位置與 Notebook 設定相符（預設指向 `Colab Notebooks/Final/gru_release_6d/`；若放於其他位置，請於 Notebook 路徑設定欄位中調整）。
3. 以 Google Colab 開啟 `03_app/NBA_DTW_App_五球星一鍵啟動版.ipynb`，點選 **執行階段 → 全部執行（Run all）** 並授權掛載 Google Drive。
   - 相關套件（`mediapipe`、`gradio` 等）會由 Notebook 自動安裝。
4. 等待 Gradio 產生公開網址後，點擊連結即可上傳投籃影片進行 DTW V2 與 GRU 雙模型分析。

### 重新訓練 6D GRU（選用）

若需自行重跑 `02_gru_model/NBA_GRU_6D_Training.ipynb`，額外需要以下訓練資料（未上傳至 GitHub，請從雲端環境確認）：

- **快速重訓（擇一）**：備份快取檔 `clean_6d_v2_backup.npz`
- **從原始特徵重建**：`Final_Dataset/manifest_combined/` 下的索引 CSV 與對應的骨架／特徵 NPZ 檔
- 訓練完成後會輸出 `best_gru_6d.pt`、`training_summary.json` 與 `cv_5fold_confusion_matrix.png`。

---

## 6D GRU 模型規格與訓練設計

針對**小樣本、強時序性、需於 CPU 順暢推論**與**非封閉五分類（需能面對一般球友影片）**等現實需求，設計重點如下：

- **資料前處理與防資料洩漏**
  - **同來源去重**：於同一影片來源內重疊 `≥ 0.50 s` 的片段僅保留有效率較高者，避免同一球同時混入訓練與驗證集。
  - **統一 30 Hz 重採樣**：消除不同影片 FPS（如 30 fps vs 60 fps）造成的時間尺度差異；僅對內部 `≤ 0.25 s` 的短缺口做線性內插（邊界保留 `half_frame_tol = 0.025 s` 保護），不外推起訖點，並剔除六項全有效率 `< 60%` 的低品質樣本。
  - **獨立標準化**：每一折交叉驗證均僅使用該折訓練集計算 `mu` / `sd` 做 Z-score 標準化。
- **輕量架構（`ShotGRU`）**
  - 單層 GRU（`in_dim=6`, `hidden_dim=32`, `num_classes=5`, `dropout=0.35`），總參數量僅 **4,005**（GRU 層 `3,840` ＋ 分類線性層 `165`），相較於 LSTM 或 Transformer 更不易在小樣本上過擬合。
  - **純 6D 輸入**：不將缺值遮罩（mask）拼入特徵向量，防止模型產生捷徑學習（Shortcut Learning）；缺值於標準化後填 `0`，僅於時間維度使用 **Masked Temporal Mean Pooling** 跳過無效影格。
  - **雙輸出頭**：除 Softmax 分類頭外，另將 pooling 向量做 L2 正規化後與 `gallery_emb` 計算連續 **Cosine 距離**（範圍 `0 ~ 2`，`< 1` 同向、`> 1` 反向），避免面對非這五位球星的一般測試影片時強制輸出過度自信的分類結果。
- **訓練策略與自包含權重**
  - 訓練期加入有效點高斯雜訊 `N(0, 0.05)`、隨機連續影格遮罩（有效影格 `> 15` 時以 50% 機率遮蔽 2–4 格），並搭配反比頻率 `class_weight`、`label_smoothing = 0.1`、`AdamW`（`lr = 1.5e-3`, `weight_decay = 2e-2`）與 `val_loss` Early Stopping（`patience = 25`，最多 `160` epoch）。
  - 採 `FINAL_SEEDS = (42, 43, 44)` 三組隨機種子做 80/20 切分訓練，挑選 `val_loss` 最低的模型，將權重、`mu`、`sd` 與 `gallery_emb` 一併打包進 `best_gru_6d.pt`，支援 CPU 下以 `weights_only=True` 安全載入。

---

## 評估指標與研究限制

### 6D GRU 驗證結果

- **5-Fold Stratified CV**：`<待補填：請執行 training_summary.json 後填入 Top-1 / Top-3 / Macro F1>`
- **跨來源 LOSO（選用）**：`<待補填：若報告有啟用 LOSO 驗證再填入>`

*(註：上述欄位須由最終版 6D 模型實際執行結果回填，切勿混用舊版 `gru_release_v2` 實驗數據。)*

### 已知限制與後續改進方向

1. **推論耗時瓶頸**：GRU 在 CPU 上推論極快，系統整體耗時主要來自上游 **MediaPipe Pose Landmarker Heavy** 對高幀率影片的逐格骨架偵測；實測建議優先使用 30 fps 短片，未來可加入自動降幀或提供輕量偵測選項。
2. **缺乏獨立外部測試集**：DTW V2 與 GRU 的距離尺度與比對基準不同（單一參考片段 vs 多樣本向量庫），若兩模型排名出現分歧，仍需蒐集未曾進入訓練集與參考庫、且具已知標籤的跨來源影片進行客觀 Top-1 / Top-3 比較。
3. **跨機位與跨來源泛化**：不同影片來源的拍攝角度、裁切與焦段仍可能影響 2D 座標與關節角分布，後續可持續擴充多機位樣本與驗證跨來源表現。

---

## 團隊與專案資訊

- **課程／專題名稱**：`<選填：課程名稱與學期>`
- **組員與分工**：`<選填：組員姓名與各自負責模組>`
