# 台灣空氣品質互動地圖

整合環境部空氣品質與中央氣象署逐時氣象資料，在 Streamlit 地圖上查看各測站的觀測值，並參考下一小時的 PM2.5 濃度預測。

## 功能

- **即時觀測**：依時段查看 AQI、PM2.5、其他污染物與氣象資料。
- **模型特徵**：在地圖上查看過去各時段的 PM2.5 與移動平均。
- **下一小時 PM2.5 預測**：選擇測站後，查看預測時間與濃度（µg/m³）。遇到觀測缺漏時，頁面會說明資料狀況，並在可用時標示上一次可計算的預測。

## 在本機啟動

需要 Python 3.12、Google Cloud CLI，以及可執行 BigQuery 查詢並讀取歷史資料表的 Google Cloud 帳號。若使用自己的 BigQuery 專案，請調整 `app.py`、`train_model.py` 和 `main.py` 內的專案與資料表設定。

在專案根目錄開啟 PowerShell，執行：

```powershell
py -3.12 -m venv .venv312
..venv312Scriptspython.exe -m pip install -r requirements.txt
gcloud auth application-default login
..venv312Scriptspython.exe -m streamlit run .app.py
```

## 資料收集

`main.py` 讀取環境部空氣品質 API（`AQX_P_432`）與中央氣象署逐時氣象 API（`O-A0001-001`），清理並配對測站資料後寫入 BigQuery 的 `air_quality.aqi_weather_history`。執行收集流程前，請在本機 `.env` 設定 `MOENV_API_KEY` 和 `CWA_API_KEY`，並確認 Google Cloud 帳號有目標表的寫入權限。請將 `.env` 與憑證留在本機。

```powershell
..venv312Scriptspython.exe .main.py
```

## 預測與回測

Gradient Boosting 使用同一測站當下、前一小時和前兩小時的 PM2.5 實測濃度，估計下一小時的濃度。模型需要連續三筆逐時觀測。網站上的預測可作為濃度趨勢參考。

訓練腳本按時間做每週滾動回測，並以沿用當下濃度作為基準。在 2026/12/05 的回測中，模型在 82,081 筆樣本上的 MAE 為 2.942 µg/m³，基準為 3.053 µg/m³。

```powershell
..venv312Scriptspython.exe .	rain_model.py
```

## 主要檔案

| 路徑 | 用途 |
| --- | --- |
| `app.py` | Streamlit 地圖與測站預測介面 |
| `main.py` | 收集資料、清理、配對並寫入 BigQuery |
| `train_model.py` | 三小時模型、滾動回測與下一小時預測 |
| `src/features.py` | 依測站與時間建立 PM2.5 特徵 |
| `requirements.txt` | Python 依賴套件 |
| `Dockerfile` | 資料收集流程的容器設定 |
