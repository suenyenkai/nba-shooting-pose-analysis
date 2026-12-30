# 🏀 NBA 投籃姿勢相似度分析系統（DTW V2 + 6D 2D GRU）

本專題建置一套結合 **DTW V2（動態時間規整）** 與 **6D 2D GRU（門控循環單元深度學習模型）** 的雙模型投籃姿勢分析系統。使用者透過 Gradio 網頁介面上傳單段投籃影片後，系統會自動擷取人體姿態並與五位 NBA 球星進行相似度比較，提供動作對齊、四階段誤差分析與深度學習向量距離評估。

* **五位參考球星**：Stephen Curry、Klay Thompson、Jayson Tatum、Kevin Durant (KD)、Anthony Edwards (AE)

---

## 📂 專案目錄結構

```text
nba-shooting-pose-analysis/
├── README.md                                  # 專題說明文件
├── 01_data_prep/
│   ├── NBA_pose_pipeline_整理工作版.ipynb      # 骨架擷取、6D 特徵計算與前處理
│   └── （選傳）manifest CSV 索引表             # 資料集樣本與品質統計
├── 02_gru_model/
│   ├── NBA_GRU_6D_Training.ipynb              # 6D 2D GRU 完整訓練、驗證與匯出管線
│   ├── best_gru_6d.pt                         # 正式部署用 GRU 權重（含 mu/sd 與 gallery_emb）
│   └── （選傳）training_summary.json / 圖表    # 訓練超參數與 5-Fold 混淆矩陣
└── 03_app/
    ├── NBA_DTW_App_五球星整合版.ipynb          # DTW V2、四階段誤差與 Gradio 完整程式
    └── NBA_DTW_App_五球星一鍵啟動版.ipynb      # 一鍵啟動 Gradio 雙模型介面主程式
```

---

## 🧠 系統架構與雙模型定位

系統採用「共用上游特徵擷取＋雙模型平行分析」架構，兩者共用完全相同的 6 項 2D 投籃特徵（`right_elbow_angle`、`right_shoulder_angle`、`right_knee_angle`、`right_wrist_x`、`right_wrist_y`、`torso_tilt`）：

1. **上游姿態擷取（MediaPipe Pose Landmarker Heavy）**
   * 從上傳影片逐格偵測 2D 關鍵點，輸出包含時間戳記與有效遮罩的 `user_features.npz`。
2. **DTW V2 分支（局部時序對齊）**
   * 將使用者序列與五位球星各自單一代表影片進行彈性時間對齊（`Window = 0.35`）。
   * 優勢：免訓練、可解釋性高，能拆解四個投籃階段與單一關節的 MAE / RMSE 誤差。
3. **6D 2D GRU 分支（全局時序表徵）**
   * 統一重採樣至 **30 Hz**（`<= 0.25s` 短缺口線性插值，不外推）、純 6D Z-score 標準化輸入（不拼接 Mask 通道）。
   * 採用單層 `GRU (hidden_dim=32)` + **Masked Mean Pooling** + 雙輸出頭：
     * **檢索頭**：L2 正規化向量與參考庫計算 **Cosine 距離**（`0~2`，越小越像）。
     * **分類頭**：線性層輸出五球星 **Softmax 機率**。

---

## 🚀 使用與執行方式（Google Colab）

由於模型與姿態偵測相依檔案較大，本系統預設於 **Google Colab** 掛載 Google Drive 執行。

### 1. 事前準備（大檔案配置）
請在 Google Drive 建立專題資料夾（預設路徑參考 `MyDrive/Colab Notebooks/Final/`），並確認放入以下檔案：
* **MediaPipe 模型**：`NBA_Project/Models/pose_landmarker_heavy.task`（請至 Google MediaPipe 官方頁面下載，未隨 GitHub 附檔）。
* **GRU 權重檔**：`gru_release_6d/best_gru_6d.pt`（請勿更改檔名）。

### 2. 啟動 Gradio 雙模型介面
1. 使用 Google Colab 開啟 `03_app/NBA_DTW_App_五球星一鍵啟動版.ipynb`（或 `整合版`）。
2. 點選上方選單 **執行階段 → 全部執行**。
3. 等待最後一格印出 `gradio.live` 網址後點開。
4. 上傳投籃影片（自拍鏡像影片請勾選「水平翻轉」），點擊「開始五球星分析」。

> 💡 **Demo 建議**：建議使用 **30 fps、約 2～3 秒** 的短片。60 fps 影片因逐格執行 MediaPipe 姿態擷取，分析耗時會拉長至約 1～2 分鐘。

### 3. 重新訓練 GRU 模型（選用）
1. 使用 Google Colab 開啟 `02_gru_model/NBA_GRU_6D_Training.ipynb`。
2. 執行 **執行階段 → 全部執行**，會自動讀取資料集備份（`clean_6d_v2_backup.npz`）或從原始特徵清單重建，並執行 **5-Fold Stratified CV**、訓練最終模型並匯出 `best_gru_6d.pt` 與 `training_summary.json`。

---

## 🛠️ 環境與主要套件需求

* Python 3.10+
* PyTorch (`torch`)
* MediaPipe (`mediapipe`)
* Gradio (`gradio`)
* Scikit-learn (`scikit-learn`)
* NumPy / Pandas / Matplotlib

---

## ⚠️ 注意事項與研究限制

* **不附帶原始影片**：基於版權與檔案大小考量，本 Repository **不包含** 任何 NBA 原始比賽影片、測試影片、`App_Results/` 輸出資料夾與 `.task` 模型檔。
* **解讀提醒**：
  * `DTW Distance` 與 `GRU Cosine Distance` 分屬不同演算法與尺度，**不可直接相減比較**，建議併看兩者相對排名與距離分布圖。
  * 2D 座標特徵（如手腕 X/Y 與軀幹傾角）易受拍攝角度、人物距離與鏡像翻轉設定影響，結果僅供姿勢相似度參考，不代表投籃命中率或技術高低。
