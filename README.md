# 即時手部復健姿勢偵測系統（Real-time Hand Rehabilitation Gesture Detection）

> 只需一般網路攝影機，即可即時辨識腕道症候群的居家復健手勢，並自動統計伸展動作次數。

<!-- 之後放一段即時辨識畫面的 GIF：docs/demo.gif -->

## 專案簡介

腕道症候群患者在家復健時，沒有專業人員在旁指導，難以確認動作是否標準。本專題以電腦視覺搭配深度學習，從攝影機畫面擷取手部 21 個 3D 關鍵點，即時分類 8 種手勢（5 項臨床復健動作、張手、握拳、閒置），並判斷伸展動作是否完成、自動計數。

這是 5 人的計算機視覺課程專題，此 repo fork 自[團隊專案](https://github.com/pinchen1017/Rehabilitation-Hand-Detection)，整合了組員的正式版程式與我的實驗紀錄。

## 我負責的部分

我負責**特徵設計與模型的實驗驗證**（[`experiments/`](experiments/)），組員 Risto 再依實驗結果整合成正式程式（[`src/`](src/)）。

- **發現問題**：只用 X、Y 座標時，拇指屈曲與張手、拇指內握與外握等手勢在平面上幾乎重疊，模型難以區分
- **加入 Z 軸深度**：納入 MediaPipe 的相對深度，輸入從 42 維擴充為 63 維，並設計 XY 與 XYZ 的對照實驗驗證效果
- **調整 DNN 架構**：以 TensorFlow / Keras 嘗試不同網路深度，加入 L2 正則化、Dropout、資料增強（高斯雜訊）與 Early Stopping，改善部分類別召回率偏低與過擬合
- **即時推論原型**：以 OpenCV 讀取攝影機畫面，即時顯示手部骨架、辨識結果與信心度，並處理左右手鏡像

## 成果

最終模型（[`training_logs/`](training_logs/)，測試集 2,401 筆、8 類）：

| 模型 | 測試集準確率 |
|---|---|
| Basic 模型 | 96.08% |
| **Enhanced 模型（XYZ，63 維）** | **98.38%** |

限制：資料為單純背景、健康受試者拍攝，尚未在複雜環境與實際患者上驗證。

## 技術

Python 3.10 · TensorFlow / Keras · MediaPipe · OpenCV · scikit-learn · NumPy / Pandas

## 專案結構

```
src/            正式版程式：即時辨識、伸展計數、資料蒐集、訓練（組員整合）
experiments/    我的 XYZ 特徵與 DNN 實驗 notebook、即時推論原型
models/         訓練好的模型
training_logs/  分類報告、混淆矩陣、loss 曲線
docs/           完整專題報告
```

## 團隊

郭品陳、Risto、許靜諭（[@fishwhile](https://github.com/fishwhile)）及另兩位組員

---

## 環境需求

- Python 3.10
- 攝影機
- Windows 系統（中文字體支援）

## 安裝

```bash
# 建立虛擬環境
py -3.10 -m venv venv

# 啟動虛擬環境
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# 安裝依賴
pip install -r requirements.txt
```

## 使用方式

### 即時辨識模式

```bash
python src/main.py
```

#### 快捷鍵

| 按鍵 | 功能 |
|------|------|
| q | 退出程式 |
| r | 重置統計 |

### 資料蒐集模式

蒐集手勢特徵點資料以訓練模型。

```bash
python src/data_collector.py
```

#### 快捷鍵

| 按鍵 | 功能 |
|------|------|
| 0-7 | 選擇目標手勢類別 |
| 空白鍵 | 切換蒐集狀態(開/關)，以蒐集當前手勢資料 |
| q | 退出程式 |

### 資料前處理

處理蒐集的原始資料，進行正規化與資料分割。

```bash
python src/data_preprocessor.py
```

### 模型訓練

訓練手勢分類模型。

```bash
python src/model_trainer.py              # 訓練基礎與增強模型
python src/model_trainer.py -m basic     # 僅訓練基礎模型
python src/model_trainer.py -m enhanced  # 僅訓練增強模型
```

## 手勢類別

| 編號 | 名稱 | 說明 |
|------|------|------|
| 0 | idle | 手放鬆 |
| 1 | hook | 勾拳 |
| 2 | angry_fist | 生氣握拳 |
| 3 | thumb_flextion | 拇指彎曲 |
| 4 | straight_fist | 直拳 |
| 5 | the_duck | 鴨子 |
| 6 | fist | 拇指在內握拳 |
| 7 | spend_hand | 手指伸展 |

## 伸展動作判定

有效伸展動作需滿足：

1. 維持非張開手勢 ≥2 秒
2. 維持手指伸展 ≥2 秒
3. 維持**相同**非張開手勢 ≥2 秒

## 專案結構

```
src/
├── main.py              # 主程式（即時辨識）
├── config.py            # 設定常數
├── hand_detector.py     # 手部偵測器
├── gesture_classifier.py # 手勢分類器
├── stretch_tracker.py   # 伸展追蹤器
├── ui_renderer.py       # UI 渲染器
├── data_collector.py    # 資料蒐集腳本
├── data_preprocessor.py # 前處理工具
├── model_trainer.py     # 訓練流程
└── training_utils.py    # 訓練工具

data/
├── raw/                 # 原始蒐集的 CSV 檔案
└── processed/           # 前處理後的資料集

models/
├── basic_model.h5       # 基礎訓練模型
└── enhanced_model.h5    # 增強訓練模型

training_logs/           # 訓練歷史和圖表
└── plots/
```

## 授權

MIT License
