# 用來尋找兩個API 最接近的站點
# 使用經緯度進行

import math

import pandas as pd


def haversine_distance(
    latitude_1: float,
    longitude_1: float,
    latitude_2: float,
    longitude_2: float,
) -> float:
    """
    計算兩個經緯度座標之間的球面距離。

    回傳單位：公里
    """
    earth_radius_km = 6371.0

    lat1 = math.radians(latitude_1)
    lon1 = math.radians(longitude_1)
    lat2 = math.radians(latitude_2)
    lon2 = math.radians(longitude_2)

    delta_latitude = lat2 - lat1
    delta_longitude = lon2 - lon1

    a = (
        math.sin(delta_latitude / 2) ** 2
        + math.cos(lat1)
        * math.cos(lat2)
        * math.sin(delta_longitude / 2) ** 2
    )

    c = 2 * math.atan2(
        math.sqrt(a),
        math.sqrt(1 - a),
    )

    return earth_radius_km * c


def create_station_mapping(
    aqi_dataframe: pd.DataFrame,
    weather_dataframe: pd.DataFrame,
) -> pd.DataFrame:
    """
    為每一個 AQI 測站尋找最近的氣象站。
    """

    required_aqi_columns = {
        "site_id",
        "site_name",
        "county",
        "latitude",
        "longitude",
    }

    required_weather_columns = {
        "station_id",
        "station_name",
        "county",
        "latitude",
        "longitude",
    }

    missing_aqi_columns = (
        required_aqi_columns
        - set(aqi_dataframe.columns)
    )

    missing_weather_columns = (
        required_weather_columns
        - set(weather_dataframe.columns)
    )

    if missing_aqi_columns:
        raise KeyError(
            f"AQI 缺少欄位：{missing_aqi_columns}"
        )

    if missing_weather_columns:
        raise KeyError(
            f"氣象資料缺少欄位："
            f"{missing_weather_columns}"
        )

    # 每個 AQI 測站只保留一筆
    aqi_stations = (
        aqi_dataframe[
            [
                "site_id",
                "site_name",
                "county",
                "latitude",
                "longitude",
            ]
        ]
        .dropna(
            subset=[
                "latitude",
                "longitude",
            ]
        )
        .drop_duplicates(
            subset=["site_id"]
        )
        .reset_index(drop=True)
    )

    # 每個氣象站只保留一筆
    weather_stations = (
        weather_dataframe[
            [
                "station_id",
                "station_name",
                "county",
                "latitude",
                "longitude",
            ]
        ]
        .dropna(
            subset=[
                "latitude",
                "longitude",
            ]
        )
        .drop_duplicates(
            subset=["station_id"]
        )
        .reset_index(drop=True)
    )

    mapping_records = []

    for _, aqi_station in aqi_stations.iterrows():
        nearest_station = None
        nearest_distance = float("inf")

        for _, weather_station in weather_stations.iterrows():
            distance = haversine_distance(
                latitude_1=aqi_station["latitude"],
                longitude_1=aqi_station["longitude"],
                latitude_2=weather_station["latitude"],
                longitude_2=weather_station["longitude"],
            )

            if distance < nearest_distance:
                nearest_distance = distance
                nearest_station = weather_station

        if nearest_station is not None:
            mapping_records.append(
                {
                    "aqi_site_id": (
                        aqi_station["site_id"]
                    ),
                    "aqi_site_name": (
                        aqi_station["site_name"]
                    ),
                    "aqi_county": (
                        aqi_station["county"]
                    ),
                    "aqi_latitude": (
                        aqi_station["latitude"]
                    ),
                    "aqi_longitude": (
                        aqi_station["longitude"]
                    ),
                    "weather_station_id": (
                        nearest_station[
                            "station_id"
                        ]
                    ),
                    "weather_station_name": (
                        nearest_station[
                            "station_name"
                        ]
                    ),
                    "weather_county": (
                        nearest_station["county"]
                    ),
                    "weather_latitude": (
                        nearest_station["latitude"]
                    ),
                    "weather_longitude": (
                        nearest_station["longitude"]
                    ),
                    "distance_km": round(
                        nearest_distance,
                        3,
                    ),
                }
            )

    mapping_dataframe = pd.DataFrame(
        mapping_records
    )

    return mapping_dataframe


def add_mapping_quality_flags(
    station_mapping: pd.DataFrame,
) -> pd.DataFrame:
    """
    為測站配對表新增品質檢查欄位。

    新增欄位：
    - county_match
    - distance_quality
    - distance_warning_flag
    - road_station_flag
    """

    df = station_mapping.copy()

    required_columns = {
        "aqi_county",
        "weather_county",
        "weather_station_name",
        "distance_km",
    }

    missing_columns = (
        required_columns
        - set(df.columns)
    )

    if missing_columns:
        raise KeyError(
            f"配對資料缺少必要欄位："
            f"{sorted(missing_columns)}"
        )

    # 統一縣市名稱
    df["aqi_county"] = (
        df["aqi_county"]
        .astype("string")
        .str.replace("台", "臺", regex=False)
        .str.strip()
    )

    df["weather_county"] = (
        df["weather_county"]
        .astype("string")
        .str.replace("台", "臺", regex=False)
        .str.strip()
    )

    # 距離欄位轉成數值
    df["distance_km"] = pd.to_numeric(
        df["distance_km"],
        errors="coerce",
    )

    # 是否同縣市
    df["county_match"] = (
        df["aqi_county"]
        == df["weather_county"]
    )

    # 距離品質分類
    df["distance_quality"] = pd.cut(
        df["distance_km"],
        bins=[
            -float("inf"),
            2,
            5,
            10,
            float("inf"),
        ],
        labels=[
            "excellent",
            "acceptable",
            "check",
            "warning",
        ],
        include_lowest=True,
    )

    # 超過 5 公里標記
    df["distance_warning_flag"] = (
        df["distance_km"] > 5
    )

    # 道路型氣象站
    road_station_pattern = (
        r"國[一二三四五六七八九十]"
        r"|西濱"
        r"|高架"
        r"|[NS]\d+K"
    )

    df["road_station_flag"] = (
        df["weather_station_name"]
        .astype("string")
        .str.contains(
            road_station_pattern,
            regex=True,
            case=False,
            na=False,
        )
    )

    return df