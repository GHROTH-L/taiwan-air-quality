import logging
import time
from bisect import bisect_right

import pandas as pd
import pydeck as pdk
import streamlit as st

from google.api_core.exceptions import GoogleAPIError
from google.cloud import bigquery

from src.features import create_pm25_features
from train_model import FEATURE_COLUMNS, FORECAST_HORIZON, forecast_latest, load_forecast_history, prepare_forecast_data
import streamlit.components.v1 as components


# ============================================================
# Streamlit 頁面設定
# ============================================================
st.set_page_config(
    page_title="台灣空氣品質地圖",
    page_icon="🌏",
    layout="wide",
)


# ============================================================
# GCP / BigQuery
# ============================================================
PROJECT_ID = "pro-kayak-309307"

TABLE_ID = (
    "pro-kayak-309307."
    "air_quality."
    "aqi_weather_history"
)


# ============================================================
# BigQuery
# ============================================================
@st.cache_data(ttl=3600)
def load_data():

    client = bigquery.Client(
        project=PROJECT_ID
    )

    query = f"""
    SELECT
        site_id,
        site_name,
        county,
        observation_time,
        latitude,
        longitude,

        aqi,

        pm25,
        pm25_avg,
        pm10,

        o3,
        o3_8hr,

        co,
        so2,
        no2,

        temperature,
        relative_humidity,
        weather_wind_speed,
        weather_wind_direction,
        precipitation,
        air_pressure

    FROM `{TABLE_ID}`

    WHERE observation_time >=
        DATETIME_SUB(
            CURRENT_DATETIME("Asia/Taipei"),
            INTERVAL 14 DAY
        )

    ORDER BY
        observation_time,
        site_id
    """

    df = (
        client
        .query(query)
        .to_dataframe()
    )

    df["observation_time"] = pd.to_datetime(
        df["observation_time"],
        errors="coerce",
    )

    return df


@st.cache_data(ttl=3600, show_spinner="正在準備 PM2.5 預測…")
def load_pm25_forecast():
    features, labelled = prepare_forecast_data(load_forecast_history())
    latest = features["observation_time"].max()
    forecasts = forecast_latest(features, labelled)
    missing_hours = []
    if forecasts.empty and pd.notna(latest):
        have_pm25 = features.loc[features["pm25"].notna(), "observation_time"]
        required = pd.date_range(end=latest, periods=3, freq="h")
        missing_hours = required.difference(pd.DatetimeIndex(have_pm25.unique())).tolist()
        last_complete = features.dropna(subset=FEATURE_COLUMNS)["observation_time"].max()
        if pd.notna(last_complete) and last_complete < latest:
            forecasts = forecast_latest(features, labelled, observation_time=last_complete)
    return forecasts[["site_id", "forecast_time", "next_pm25"]], latest, missing_hours


def show_pm25_forecast(observations):
    st.subheader("下一小時 PM2.5 預測")
    stations = (
        observations.dropna(subset=["site_id", "site_name"])
        .drop_duplicates("site_id", keep="last")
        .sort_values(["site_name", "site_id"])
        .set_index("site_id")["site_name"]
    )
    if stations.empty:
        st.info("目前沒有測站可供預測。")
        return

    site_id = st.selectbox("預測測站", stations.index.tolist(), format_func=stations.__getitem__)
    try:
        forecasts, latest, missing_hours = load_pm25_forecast()
    except (GoogleAPIError, ValueError):
        logging.getLogger(__name__).exception("Unable to load PM2.5 forecast")
        st.info("目前無法取得 PM2.5 預測。")
        return

    if missing_hours:
        times = "、".join(f"{hour:%m/%d %H:%M}" for hour in missing_hours)
        st.info(f"最新觀測為 {latest:%m/%d %H:%M}。缺少 {times} 的 PM2.5 資料，目前無法產生新的下一小時預測。")

    station = forecasts.loc[forecasts["site_id"].eq(str(site_id).strip())]
    if station.empty:
        st.info("該測站目前沒有可用的下一小時預測。")
        return

    time = station["forecast_time"].iat[0]
    pm25 = station["next_pm25"].iat[0]
    current_hour = pd.Timestamp.now(tz="Asia/Taipei").floor("h").tz_localize(None)
    if time < latest + FORECAST_HORIZON or time < current_hour:
        st.metric(f"上一次可計算的預測｜{time:%m/%d %H:%M}（台灣時間）", f"{pm25:.1f} µg/m³")
    else:
        st.metric(f"{time:%m/%d %H:%M}（台灣時間）", f"{pm25:.1f} µg/m³")


# ============================================================
# AQI 顏色
# ============================================================
COLOR_GOOD = [
    0,
    228,
    0,
    220,
]

COLOR_MODERATE = [
    255,
    255,
    0,
    220,
]

COLOR_SENSITIVE = [
    255,
    126,
    0,
    220,
]

COLOR_UNHEALTHY = [
    255,
    0,
    0,
    220,
]

COLOR_VERY_UNHEALTHY = [
    143,
    63,
    151,
    220,
]

COLOR_HAZARDOUS = [
    126,
    0,
    35,
    220,
]

COLOR_HAZARDOUS_HIGH = [
    89,
    0,
    25,
    220,
]


# ============================================================
# 氣象視覺分級顏色
#
# 這些不是 AQI 官方健康分級
# ============================================================
COLOR_LEVEL_1 = [
    49,
    130,
    189,
    220,
]

COLOR_LEVEL_2 = [
    107,
    174,
    214,
    220,
]

COLOR_LEVEL_3 = [
    158,
    202,
    225,
    220,
]

COLOR_LEVEL_4 = [
    253,
    174,
    107,
    220,
]

COLOR_LEVEL_5 = [
    215,
    48,
    39,
    220,
]


# ============================================================
# 指標分級設定
#
# levels 使用 max 判斷，
# 可以避免 15.4～15.5 之間的小數落入空隙。
# ============================================================
metric_config = {

    # ========================================================
    # AQI
    # ========================================================
    "aqi": {
        "unit": "",
        "classification": "AQI",
        "description": (
            "環境部公布之即時 AQI 指標"
        ),

        "levels": [
            {
                "max": 50,
                "range": "0–50",
                "label": "良好",
                "color": COLOR_GOOD,
            },
            {
                "max": 100,
                "range": "51–100",
                "label": "普通",
                "color": COLOR_MODERATE,
            },
            {
                "max": 150,
                "range": "101–150",
                "label": "對敏感族群不健康",
                "color": COLOR_SENSITIVE,
            },
            {
                "max": 200,
                "range": "151–200",
                "label": "對所有族群不健康",
                "color": COLOR_UNHEALTHY,
            },
            {
                "max": 300,
                "range": "201–300",
                "label": "非常不健康",
                "color": COLOR_VERY_UNHEALTHY,
            },
            {
                "max": 400,
                "range": "301–400",
                "label": "危害",
                "color": COLOR_HAZARDOUS,
            },
            {
                "max": 500,
                "range": "401–500",
                "label": "危害",
                "color": COLOR_HAZARDOUS_HIGH,
            },
        ],
    },


    # ========================================================
    # PM2.5 24 小時平均
    # ========================================================
    "pm25_avg": {
        "unit": "μg/m³",
        "classification": "AQI",
        "description": (
        "PM2.5 移動平均值"),
        "levels": [
            {
                "max": 15.4,
                "range": "0.0–15.4",
                "label": "良好",
                "color": COLOR_GOOD,
            },
            {
                "max": 35.4,
                "range": "15.5–35.4",
                "label": "普通",
                "color": COLOR_MODERATE,
            },
            {
                "max": 54.4,
                "range": "35.5–54.4",
                "label": "對敏感族群不健康",
                "color": COLOR_SENSITIVE,
            },
            {
                "max": 150.4,
                "range": "54.5–150.4",
                "label": "對所有族群不健康",
                "color": COLOR_UNHEALTHY,
            },
            {
                "max": 250.4,
                "range": "150.5–250.4",
                "label": "非常不健康",
                "color": COLOR_VERY_UNHEALTHY,
            },
            {
                "max": 350.4,
                "range": "250.5–350.4",
                "label": "危害",
                "color": COLOR_HAZARDOUS,
            },
            {
                "max": 500.4,
                "range": "350.5–500.4",
                "label": "危害",
                "color": COLOR_HAZARDOUS_HIGH,
            },
        ],
    },


    # ========================================================
    # PM2.5 即時值
    #
    # 使用同一組濃度級距作視覺參考，
    #
    # ========================================================
    "pm25": {
        "unit": "μg/m³",
        "classification": "AQI_REFERENCE",
        "description": (
            "PM2.5 即時觀測濃度"
        ),

        "levels": [
            {
                "max": 15.4,
                "range": "0.0–15.4",
                "label": "良好級距",
                "color": COLOR_GOOD,
            },
            {
                "max": 35.4,
                "range": "15.5–35.4",
                "label": "普通級距",
                "color": COLOR_MODERATE,
            },
            {
                "max": 54.4,
                "range": "35.5–54.4",
                "label": "敏感族群不健康級距",
                "color": COLOR_SENSITIVE,
            },
            {
                "max": 150.4,
                "range": "54.5–150.4",
                "label": "所有族群不健康級距",
                "color": COLOR_UNHEALTHY,
            },
            {
                "max": 250.4,
                "range": "150.5–250.4",
                "label": "非常不健康級距",
                "color": COLOR_VERY_UNHEALTHY,
            },
            {
                "max": 350.4,
                "range": "250.5–350.4",
                "label": "危害級距",
                "color": COLOR_HAZARDOUS,
            },
            {
                "max": 500.4,
                "range": "350.5–500.4",
                "label": "危害級距",
                "color": COLOR_HAZARDOUS_HIGH,
            },
        ],
    },


    # ========================================================
    # PM10
    # ========================================================
    "pm10": {
        "unit": "μg/m³",
        "classification": "AQI_REFERENCE",
        "description": (
            "PM10 即時觀測濃度"),
        "levels": [
            {
                "max": 50,
                "range": "0–50",
                "label": "良好",
                "color": COLOR_GOOD,
            },
            {
                "max": 100,
                "range": "51–100",
                "label": "普通",
                "color": COLOR_MODERATE,
            },
            {
                "max": 254,
                "range": "101–254",
                "label": "對敏感族群不健康",
                "color": COLOR_SENSITIVE,
            },
            {
                "max": 354,
                "range": "255–354",
                "label": "對所有族群不健康",
                "color": COLOR_UNHEALTHY,
            },
            {
                "max": 424,
                "range": "355–424",
                "label": "非常不健康",
                "color": COLOR_VERY_UNHEALTHY,
            },
            {
                "max": 504,
                "range": "425–504",
                "label": "危害",
                "color": COLOR_HAZARDOUS,
            },
            {
                "max": 604,
                "range": "505–604",
                "label": "危害",
                "color": COLOR_HAZARDOUS_HIGH,
            },
        ],
    },


    # ========================================================
    # CO 8 小時平均
    # ========================================================
    "co": {
        "unit": "ppm",
        "classification": "AQI_REFERENCE",
        "description": (
            "CO 即時觀測濃度"
        ),
        "levels": [
            {
                "max": 4.4,
                "range": "0–4.4",
                "label": "良好",
                "color": COLOR_GOOD,
            },
            {
                "max": 9.4,
                "range": "4.5–9.4",
                "label": "普通",
                "color": COLOR_MODERATE,
            },
            {
                "max": 12.4,
                "range": "9.5–12.4",
                "label": "對敏感族群不健康",
                "color": COLOR_SENSITIVE,
            },
            {
                "max": 15.4,
                "range": "12.5–15.4",
                "label": "對所有族群不健康",
                "color": COLOR_UNHEALTHY,
            },
            {
                "max": 30.4,
                "range": "15.5–30.4",
                "label": "非常不健康",
                "color": COLOR_VERY_UNHEALTHY,
            },
            {
                "max": 40.4,
                "range": "30.5–40.4",
                "label": "危害",
                "color": COLOR_HAZARDOUS,
            },
            {
                "max": 50.4,
                "range": "40.5–50.4",
                "label": "危害",
                "color": COLOR_HAZARDOUS_HIGH,
            },
        ],
    },


    # ========================================================
    # SO2 一小時平均
    # ========================================================
    "so2": {
        "unit": "ppb",
        "classification": "AQI_REFERENCE",
        "description": (
            "SO₂ 即時觀測濃度"
        ),
        "levels": [
            {
                "max": 20,
                "range": "0–20",
                "label": "良好",
                "color": COLOR_GOOD,
            },
            {
                "max": 75,
                "range": "21–75",
                "label": "普通",
                "color": COLOR_MODERATE,
            },
            {
                "max": 185,
                "range": "76–185",
                "label": "對敏感族群不健康",
                "color": COLOR_SENSITIVE,
            },
            {
                "max": 304,
                "range": "186–304",
                "label": "對所有族群不健康",
                "color": COLOR_UNHEALTHY,
            },
            {
                "max": 604,
                "range": "305–604",
                "label": "非常不健康",
                "color": COLOR_VERY_UNHEALTHY,
            },
            {
                "max": 804,
                "range": "605–804",
                "label": "危害",
                "color": COLOR_HAZARDOUS,
            },
            {
                "max": 1004,
                "range": "805–1004",
                "label": "危害",
                "color": COLOR_HAZARDOUS_HIGH,
            },
        ],
    },


    # ========================================================
    # NO2 一小時平均
    # ========================================================
    "no2": {
        "unit": "ppb",
        "classification": "AQI_REFERENCE",
        "description": (
            "NO₂ 即時觀測濃度"
        ),
        "levels": [
            {
                "max": 30,
                "range": "0–30",
                "label": "良好",
                "color": COLOR_GOOD,
            },
            {
                "max": 100,
                "range": "31–100",
                "label": "普通",
                "color": COLOR_MODERATE,
            },
            {
                "max": 360,
                "range": "101–360",
                "label": "對敏感族群不健康",
                "color": COLOR_SENSITIVE,
            },
            {
                "max": 649,
                "range": "361–649",
                "label": "對所有族群不健康",
                "color": COLOR_UNHEALTHY,
            },
            {
                "max": 1249,
                "range": "650–1249",
                "label": "非常不健康",
                "color": COLOR_VERY_UNHEALTHY,
            },
            {
                "max": 1649,
                "range": "1250–1649",
                "label": "危害",
                "color": COLOR_HAZARDOUS,
            },
            {
                "max": 2049,
                "range": "1650–2049",
                "label": "危害",
                "color": COLOR_HAZARDOUS_HIGH,
            },
        ],
    },


    # ========================================================
    # O3 8 小時平均
    #
    # 依你提供的 AQI 表。
    # 301 以上沒有 O3 8hr 對應值，因此只列到 200 ppb。
    # ========================================================
    "o3_8hr": {
        "unit": "ppb",
        "classification": "AQI",
        "description": (
            "O₃ 8 小時平均值"
        ),

        "levels": [
            {
                "max": 54,
                "range": "0–54",
                "label": "良好",
                "color": COLOR_GOOD,
            },
            {
                "max": 70,
                "range": "55–70",
                "label": "普通",
                "color": COLOR_MODERATE,
            },
            {
                "max": 85,
                "range": "71–85",
                "label": "對敏感族群不健康",
                "color": COLOR_SENSITIVE,
            },
            {
                "max": 105,
                "range": "86–105",
                "label": "對所有族群不健康",
                "color": COLOR_UNHEALTHY,
            },
            {
                "max": 200,
                "range": "106–200",
                "label": "非常不健康",
                "color": COLOR_VERY_UNHEALTHY,
            },
        ],
    },


    # ========================================================
    # O3 即時值
    #
    # 即時值不直接當成 O3 8hr AQI，
    # 因此使用視覺分級。
    # ========================================================
    "o3": {
        "unit": "ppb",
        "classification": "AQI_REFERENCE",
        "description": (
            "O₃ 即時觀測濃度"
        ),

        "levels": [
            {
                "max": 50,
                "range": "0–50",
                "label": "低",
                "color": COLOR_LEVEL_1,
            },
            {
                "max": 100,
                "range": "51–100",
                "label": "中低",
                "color": COLOR_LEVEL_2,
            },
            {
                "max": 150,
                "range": "101–150",
                "label": "中",
                "color": COLOR_LEVEL_3,
            },
            {
                "max": 250,
                "range": "151–250",
                "label": "高",
                "color": COLOR_LEVEL_4,
            },
            {
                "max": 600,
                "range": "251+",
                "label": "很高",
                "color": COLOR_LEVEL_5,
            },
        ],
    },


    # ========================================================
    # 溫度
    # 視覺分級，非官方健康標準
    # ========================================================
    "temperature": {
        "unit": "°C",
        "classification": "視覺分級",
        "levels": [
            {
                "max": 10,
                "range": "≤10",
                "label": "很低",
                "color": COLOR_LEVEL_1,
            },
            {
                "max": 20,
                "range": "10–20",
                "label": "低",
                "color": COLOR_LEVEL_2,
            },
            {
                "max": 28,
                "range": "20–28",
                "label": "中",
                "color": COLOR_LEVEL_3,
            },
            {
                "max": 34,
                "range": "28–34",
                "label": "高",
                "color": COLOR_LEVEL_4,
            },
            {
                "max": 50,
                "range": ">34",
                "label": "很高",
                "color": COLOR_LEVEL_5,
            },
        ],
    },


    # ========================================================
    # 相對濕度
    # ========================================================
    "relative_humidity": {
        "unit": "%",
        "classification": "視覺分級",
        "levels": [
            {
                "max": 30,
                "range": "0–30",
                "label": "很低",
                "color": COLOR_LEVEL_1,
            },
            {
                "max": 50,
                "range": "31–50",
                "label": "低",
                "color": COLOR_LEVEL_2,
            },
            {
                "max": 70,
                "range": "51–70",
                "label": "中",
                "color": COLOR_LEVEL_3,
            },
            {
                "max": 85,
                "range": "71–85",
                "label": "高",
                "color": COLOR_LEVEL_4,
            },
            {
                "max": 100,
                "range": "86–100",
                "label": "很高",
                "color": COLOR_LEVEL_5,
            },
        ],
    },


    # ========================================================
    # 風速
    # ========================================================
    "weather_wind_speed": {
        "unit": "m/s",
        "classification": "視覺分級",
        "levels": [
            {
                "max": 1,
                "range": "0–1",
                "label": "微弱",
                "color": COLOR_LEVEL_1,
            },
            {
                "max": 3,
                "range": "1–3",
                "label": "偏弱",
                "color": COLOR_LEVEL_2,
            },
            {
                "max": 6,
                "range": "3–6",
                "label": "中等",
                "color": COLOR_LEVEL_3,
            },
            {
                "max": 10,
                "range": "6–10",
                "label": "偏強",
                "color": COLOR_LEVEL_4,
            },
            {
                "max": 100,
                "range": ">10",
                "label": "強",
                "color": COLOR_LEVEL_5,
            },
        ],
    },


    # ========================================================
    # 降雨
    # ========================================================
    "precipitation": {
        "unit": "mm",
        "classification": "視覺分級",
        "levels": [
            {
                "max": 0,
                "range": "0",
                "label": "無雨",
                "color": COLOR_LEVEL_1,
            },
            {
                "max": 2.5,
                "range": "0–2.5",
                "label": "微量",
                "color": COLOR_LEVEL_2,
            },
            {
                "max": 10,
                "range": "2.5–10",
                "label": "偏低",
                "color": COLOR_LEVEL_3,
            },
            {
                "max": 25,
                "range": "10–25",
                "label": "偏高",
                "color": COLOR_LEVEL_4,
            },
            {
                "max": 1000,
                "range": ">25",
                "label": "高",
                "color": COLOR_LEVEL_5,
            },
        ],
    },


    # ========================================================
    # 氣壓
    # ========================================================
    "air_pressure": {
        "unit": "hPa",
        "classification": "視覺分級",
        "levels": [
            {
                "max": 980,
                "range": "≤980",
                "label": "很低",
                "color": COLOR_LEVEL_1,
            },
            {
                "max": 995,
                "range": "981–995",
                "label": "低",
                "color": COLOR_LEVEL_2,
            },
            {
                "max": 1010,
                "range": "996–1010",
                "label": "中",
                "color": COLOR_LEVEL_3,
            },
            {
                "max": 1025,
                "range": "1011–1025",
                "label": "高",
                "color": COLOR_LEVEL_4,
            },
            {
                "max": 1100,
                "range": ">1025",
                "label": "很高",
                "color": COLOR_LEVEL_5,
            },
        ],
    },
}


# ============================================================
# PM2.5 模型特徵
#
# 使用 PM2.5 相同色階作視覺比較。
# 不是正式 AQI 判定。
# ============================================================
pm25_feature_columns = [
    "pm25_lag_1",
    "pm25_lag_2",
    "pm25_lag_3",
    "pm25_lag_4",
    "pm25_lag_5",
    "pm25_lag_6",
    "pm25_lag_12",
    "pm25_lag_24",
    "pm25_roll_mean_3",
    "pm25_roll_mean_6",
]


for column in pm25_feature_columns:

    metric_config[column] = {
        "unit": "μg/m³",
        "classification": "PM2.5參考",
        "levels": metric_config[
            "pm25"
        ]["levels"],
    }


# ============================================================
# 數值 → 等級
# ============================================================
def get_metric_level(
    value,
    config,
):

    if pd.isna(value):

        return {
            "label": "無資料",
            "range": "",
            "color": [
                150,
                150,
                150,
                150,
            ],
            "index": 0,
        }

    value = float(value)

    for index, level in enumerate(
        config["levels"],
        start=1,
    ):

        if value <= level["max"]:

            return {
                "label":
                    level["label"],

                "range":
                    level["range"],

                "color":
                    level["color"],

                "index":
                    index,
            }

    last_level = (
        config["levels"][-1]
    )

    return {
        "label": "超出最高級距",
        "range": (
            f">{last_level['range']}"
        ),
        "color": (
            last_level["color"]
        ),
        "index": (
            len(
                config["levels"]
            )
        ),
    }


# ============================================================
# 風向 → 中文
# ============================================================
def wind_direction_to_text(
    direction,
):

    if pd.isna(direction):

        return "無資料"

    direction = (
        float(direction)
        % 360
    )

    if (
        direction >= 337.5
        or direction < 22.5
    ):

        return "北風"

    elif direction < 67.5:

        return "東北風"

    elif direction < 112.5:

        return "東風"

    elif direction < 157.5:

        return "東南風"

    elif direction < 202.5:

        return "南風"

    elif direction < 247.5:

        return "西南風"

    elif direction < 292.5:

        return "西風"

    else:

        return "西北風"


# ============================================================
# 讀資料
# ============================================================
df = load_data()


if df.empty:

    st.error(
        "BigQuery 目前沒有可顯示資料。"
    )

    st.stop()


# ============================================================
# 標題
# ============================================================
st.title(
    "台灣空氣品質互動地圖"
)

st.caption(
    "資料來源：環境部空氣品質監測資料與中央氣象署氣象資料"
)


# ============================================================
# 資料類型
# ============================================================
forecast_option = "下一小時 PM2.5 預測"
data_type = st.selectbox(
    "選擇資料類型",
    options=["即時觀測", "模型特徵", forecast_option],
)

if data_type == forecast_option:
    show_pm25_forecast(df)
    st.stop()


# ============================================================
# 即時觀測
# ============================================================
observation_metrics = {

    "AQI":
        "aqi",

    "PM2.5 即時值":
        "pm25",

    "PM2.5 移動平均":
        "pm25_avg",

    "PM10":
        "pm10",

    "O₃ 即時值":
        "o3",

    "O₃ 8小時平均":
        "o3_8hr",

    "CO":
        "co",

    "SO₂":
        "so2",

    "NO₂":
        "no2",

    "溫度":
        "temperature",

    "相對濕度":
        "relative_humidity",

    "風速":
        "weather_wind_speed",

    "風向":
        "weather_wind_direction",

    "降雨量":
        "precipitation",

    "氣壓":
        "air_pressure",
}


# ============================================================
# 模型 Features
# ============================================================
feature_metrics = {

    "PM2.5 前 1 小時":
        "pm25_lag_1",

    "PM2.5 前 2 小時":
        "pm25_lag_2",

    "PM2.5 前 3 小時":
        "pm25_lag_3",

    "PM2.5 前 4 小時":
        "pm25_lag_4",

    "PM2.5 前 5 小時":
        "pm25_lag_5",

    "PM2.5 前 6 小時":
        "pm25_lag_6",

    "PM2.5 前 12 小時":
        "pm25_lag_12",

    "PM2.5 前 24 小時":
        "pm25_lag_24",

    "PM2.5 過去 3 小時平均":
        "pm25_roll_mean_3",

    "PM2.5 過去 6 小時平均":
        "pm25_roll_mean_6",
}


# ============================================================
# 選擇 DataFrame
# ============================================================
if data_type == "即時觀測":

    metric_options = (
        observation_metrics
    )

    display_df = df

else:

    metric_options = (
        feature_metrics
    )

    display_df = create_pm25_features(df)


# ============================================================
# 指標選擇
# ============================================================
metric_name = st.selectbox(
    "選擇顯示指標",
    options=list(
        metric_options.keys()
    ),
)


metric_column = (
    metric_options[
        metric_name
    ]
)


# ============================================================
# 地圖顯示方式
# ============================================================
if (
    metric_column
    != "weather_wind_direction"
):

    map_mode = st.radio(
        "地圖顯示方式",
        options=[
            "測站點",
            "熱區 + 測站點",
        ],
        horizontal=True,
    )

else:

    map_mode = "風向"


# ============================================================
# 可用時間
# ============================================================
if data_type == "模型特徵":
    display_df = display_df.dropna(subset=["latitude", "longitude", metric_column])

available_times = (
    display_df["observation_time"].dropna().drop_duplicates().sort_values().tolist()
)

if not available_times:
    if data_type == "模型特徵":
        st.info(f"這段期間沒有可顯示的「{metric_name}」，測站需要對應時段的 PM2.5 觀測資料。")
    else:
        st.error("目前沒有可以使用的觀測時間。")
    st.stop()


# ============================================================
# Session State
# ============================================================
timeline = (data_type, metric_column, tuple(available_times))
if st.session_state.get("timeline") != timeline:
    previous = st.session_state.get("selected_observation_time")
    if previous is None:
        st.session_state.time_index = len(available_times) - 1
    else:
        st.session_state.time_index = max(0, bisect_right(available_times, previous) - 1)
    st.session_state.timeline = timeline

if "is_playing" not in st.session_state:
    st.session_state.is_playing = False


# ============================================================
# 播放控制
# ============================================================
col_previous, col_play, col_next = (
    st.columns(
        [
            1,
            1,
            1,
        ]
    )
)


with col_previous:

    if st.button(
        "◀ 上一時段",
        use_container_width=True,
    ):

        st.session_state.is_playing = (
            False
        )

        st.session_state.time_index = max(
            0,
            st.session_state.time_index
            - 1,
        )


with col_play:

    play_text = (
        "⏸ 暫停"
        if st.session_state.is_playing
        else "▶ 播放"
    )

    if st.button(
        play_text,
        use_container_width=True,
    ):

        st.session_state.is_playing = (
            not
            st.session_state.is_playing
        )


with col_next:

    if st.button(
        "下一時段 ▶",
        use_container_width=True,
    ):

        st.session_state.is_playing = (
            False
        )

        st.session_state.time_index = min(
            len(available_times) - 1,
            st.session_state.time_index
            + 1,
        )


# ============================================================
# 時間軸
# ============================================================
selected_time = st.select_slider(
    "觀測時間",
    options=available_times,

    value=available_times[
        st.session_state.time_index
    ],

    format_func=lambda value: (
        value.strftime(
            "%Y-%m-%d %H:%M"
        )
    ),
)


st.session_state.time_index = (
    available_times.index(
        selected_time
    )
)
st.session_state.selected_observation_time = selected_time


# ============================================================
# 目前時間資料
# ============================================================
map_df = display_df[
    display_df[
        "observation_time"
    ]
    == selected_time
].copy()


map_df = map_df.dropna(
    subset=[
        "latitude",
        "longitude",
        metric_column,
    ]
)


# ============================================================
# 標題
# ============================================================
st.subheader(
    f"{metric_name} 空間分布"
)

st.caption(
    f"{data_type} ｜ "
    f"{selected_time:%Y-%m-%d %H:%M}"
)


# ============================================================
# 一般數值
# ============================================================
if (
    metric_column
    != "weather_wind_direction"
):

    config = (
        metric_config[
            metric_column
        ]
    )

    unit = (
        config["unit"]
    )


    # ========================================================
    # 每個測站分級
    # ========================================================
    map_df["level_info"] = (
        map_df[
            metric_column
        ]
        .apply(
            lambda value:
            get_metric_level(
                value,
                config,
            )
        )
    )


    map_df["level_label"] = (
        map_df[
            "level_info"
        ]
        .apply(
            lambda item:
            item["label"]
        )
    )


    map_df["level_range"] = (
        map_df[
            "level_info"
        ]
        .apply(
            lambda item:
            item["range"]
        )
    )


    map_df["level_index"] = (
        map_df[
            "level_info"
        ]
        .apply(
            lambda item:
            item["index"]
        )
    )


    map_df["color_r"] = (
        map_df[
            "level_info"
        ]
        .apply(
            lambda item:
            item["color"][0]
        )
    )


    map_df["color_g"] = (
        map_df[
            "level_info"
        ]
        .apply(
            lambda item:
            item["color"][1]
        )
    )


    map_df["color_b"] = (
        map_df[
            "level_info"
        ]
        .apply(
            lambda item:
            item["color"][2]
        )
    )


    map_df["color_a"] = (
        map_df[
            "level_info"
        ]
        .apply(
            lambda item:
            item["color"][3]
        )
    )


    # Heatmap 使用等級當權重
    map_df["heat_weight"] = (
        map_df["level_index"]
        .astype(float)
    )



    # ========================================================
    # 分級說明
    # ========================================================
    classification = (
        config["classification"]
    )

    description = (
        config.get(
            "description",
            metric_name,
        )
    )


    if classification == "AQI":

        st.caption(
            f"{description}。"
            "目前地圖呈現各測站當時資料，"
            "色階依 AQI 對應級距顯示。"
        )


    elif classification == "AQI_REFERENCE":

        st.caption(
            f"{description}。"
            "目前顯示的是測站當時的即時觀測狀況；"
            "色階參照 AQI 表中的濃度級距，"
            "但即時濃度不等同 AQI 計算所需的"
            "小時、8 小時或 24 小時平均值，"
            "因此僅供視覺比較，不代表正式 AQI 等級。"
        )


    elif classification == "PM2.5參考":

        st.caption(
            f"{description}。"
            "此為 PM2.5 模型衍生特徵，"
            "色階參照 PM2.5 AQI 濃度級距，"
            "僅供模型與空間分布比較，"
            "不代表正式 AQI 等級。"
        )


    else:

        st.caption(
            f"{description}。"
            "目前顯示的是測站當時的即時觀測狀況；"
            "此色階為視覺分級，"
            "不是 AQI 官方健康分級。"
        )

    # ============================================================
    # 圖例
    # ============================================================
    legend_items = []

    for level in config["levels"]:

        color = level["color"]

        legend_items.append(
            f"""
    <div style="
        display:flex;
        align-items:center;
        margin-right:18px;
        margin-bottom:8px;
        color:white;
    ">
        <div style="
            width:14px;
            height:14px;
            background-color:rgb(
                {color[0]},
                {color[1]},
                {color[2]}
            );
            border-radius:3px;
            margin-right:6px;
            flex-shrink:0;
        ">
        </div>

        <div style="
            font-family:Arial, sans-serif;
            font-size:14px;
            color:white;
            white-space:nowrap;
        ">
            {level["label"]}
            ({level["range"]})
        </div>
    </div>
    """
        )


    legend_html = f"""
    <div style="
        display:flex;
        flex-wrap:wrap;
        align-items:center;
        background-color:transparent;
        color:white;
    ">
        {''.join(legend_items)}
    </div>
    """


    components.html(
        legend_html,
        height=120,
    )


# ============================================================
# 風向
# ============================================================
else:

    unit = "°"

    map_df[
        "wind_direction_text"
    ] = (
        map_df[
            "weather_wind_direction"
        ]
        .apply(
            wind_direction_to_text
        )
    )

    st.caption(
        "氣象風向表示風從哪個方向吹來。"
    )


# ============================================================
# Layers
# ============================================================
layers = []


# ============================================================
# 風向模式
# ============================================================
if (
    metric_column
    == "weather_wind_direction"
):

    station_layer = pdk.Layer(
        "ScatterplotLayer",

        data=map_df,

        get_position=[
            "longitude",
            "latitude",
        ],

        get_fill_color=[
            80,
            120,
            180,
            190,
        ],

        get_radius=800,

        pickable=True,

        auto_highlight=True,
    )

    layers = [
        station_layer
    ]


# ============================================================
# 一般指標
# ============================================================
else:

    station_layer = pdk.Layer(
        "ScatterplotLayer",

        data=map_df,

        get_position=[
            "longitude",
            "latitude",
        ],

        get_fill_color=[
            "color_r",
            "color_g",
            "color_b",
            "color_a",
        ],

        get_radius=700,

        pickable=True,

        auto_highlight=True,
    )


    # ========================================================
    # 測站模式
    # ========================================================
    if map_mode == "測站點":

        layers = [
            station_layer
        ]


    # ========================================================
    # Heatmap 模式
    # ========================================================
    else:

        heatmap_layer = pdk.Layer(
            "HeatmapLayer",

            data=map_df,

            get_position=[
                "longitude",
                "latitude",
            ],

            get_weight=(
                "heat_weight"
            ),

            radius_pixels=45,

            intensity=1,

            threshold=0.03,
        )

        layers = [
            heatmap_layer,
            station_layer,
        ]

        st.caption(
            "熱區為測站資料的視覺化平滑呈現，"
            "不代表未設站位置的精確觀測值。"
        )


# ============================================================
# 台灣視角
# ============================================================
view_state = pdk.ViewState(
    latitude=23.7,
    longitude=121.0,
    zoom=6.7,
    pitch=0,
)


# ============================================================
# Tooltip
# ============================================================
if (
    metric_column
    == "weather_wind_direction"
):

    tooltip = {

        "html": (
            "<b>{site_name}</b>"
            "<br/>"
            "{county}"
            "<br/>"
            "風向："
            "{weather_wind_direction}°"
            "<br/>"
            "方向："
            "{wind_direction_text}"
        ),

        "style": {
            "backgroundColor":
                "white",

            "color":
                "black",
        },
    }


else:

    tooltip = {

        "html": (
            "<b>{site_name}</b>"
            "<br/>"
            "{county}"
            "<br/>"
            f"{metric_name}: "
            f"{{{metric_column}}} "
            f"{unit}"
            "<br/>"
            "分級：{level_label}"
            "<br/>"
            "級距：{level_range}"
        ),

        "style": {
            "backgroundColor":
                "white",

            "color":
                "black",
        },
    }


# ============================================================
# Deck
# ============================================================
deck = pdk.Deck(
    layers=layers,
    initial_view_state=view_state,
    tooltip=tooltip,
)


# ============================================================
# 地圖
# ============================================================
st.pydeck_chart(
    deck,
    use_container_width=True,
)


# ============================================================
# 統計
# ============================================================
col1, col2, col3 = (
    st.columns(3)
)


with col1:

    st.metric(
        "測站數",
        len(map_df),
    )


with col2:

    if not map_df.empty:

        mean_value = (
            map_df[
                metric_column
            ]
            .mean()
        )

        st.metric(
            f"平均 {metric_name}",
            f"{mean_value:.1f} {unit}",
        )

    else:

        st.metric(
            f"平均 {metric_name}",
            "無資料",
        )


with col3:

    if not map_df.empty:

        maximum_value = (
            map_df[
                metric_column
            ]
            .max()
        )

        st.metric(
            f"最高 {metric_name}",
            f"{maximum_value:.1f} {unit}",
        )

    else:

        st.metric(
            f"最高 {metric_name}",
            "無資料",
        )


# ============================================================
# 自動播放
#
# 一定放最後
# ============================================================
if st.session_state.is_playing:

    time.sleep(1)

    next_index = (
        st.session_state.time_index
        + 1
    )

    if (
        next_index
        < len(
            available_times
        )
    ):

        st.session_state.time_index = (
            next_index
        )

    else:

        st.session_state.is_playing = (
            False
        )

    st.rerun()