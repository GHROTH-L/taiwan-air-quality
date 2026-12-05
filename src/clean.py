import ast

import pandas as pd


def parse_coordinate_value(value) -> list:
    """將 CSV 中的座標字串轉回 list。"""

    if isinstance(value, list):
        return value

    if pd.isna(value):
        return []

    if isinstance(value, str):
        try:
            parsed_value = ast.literal_eval(value)

            if isinstance(parsed_value, list):
                return parsed_value

        except (ValueError, SyntaxError):
            return []

    return []


def extract_wgs84_coordinate(
    coordinates: list,
    coordinate_name: str,
) -> float | None:
    """從座標清單中擷取 WGS84 經緯度。"""

    if not isinstance(coordinates, list):
        return None

    for item in coordinates:
        if not isinstance(item, dict):
            continue

        if item.get("CoordinateName") == "WGS84":
            value = item.get(coordinate_name)

            try:
                return float(value)
            except (TypeError, ValueError):
                return None

    return None


def clean_aqi_data(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    """清理環境部 AQI 資料。"""

    df = dataframe.copy()

    df = df.rename(
        columns={
            "siteid": "site_id",
            "sitename": "site_name",
            "publishtime": "observation_time",
            "pm2.5": "pm25",
            "pm2.5_avg": "pm25_avg",
            "wind_direc": "wind_direction",
        }
    )

    selected_columns = [
        "site_id",
        "site_name",
        "county",
        "observation_time",
        "aqi",
        "status",
        "so2",
        "co",
        "o3",
        "o3_8hr",
        "pm10",
        "pm25",
        "pm25_avg",
        "no2",
        "nox",
        "no",
        "wind_speed",
        "wind_direction",
        "longitude",
        "latitude",
    ]

    missing_columns = [
        column
        for column in selected_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise KeyError(
            f"AQI 缺少必要欄位：{missing_columns}"
        )

    df = df[selected_columns]
    df["site_id"] = (
    pd.to_numeric(
        df["site_id"],
        errors="coerce",
    )
    .astype("Int64")
    .astype("string")
    )

    df = df.replace(
        {
            "": pd.NA,
            " ": pd.NA,
        }
    )

    numeric_columns = [
        "aqi",
        "so2",
        "co",
        "o3",
        "o3_8hr",
        "pm10",
        "pm25",
        "pm25_avg",
        "no2",
        "nox",
        "no",
        "wind_speed",
        "wind_direction",
        "longitude",
        "latitude",
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    df["observation_time"] = pd.to_datetime(
        df["observation_time"],
        format="%Y/%m/%d %H:%M:%S",
        errors="coerce",
    )

    df = df.drop_duplicates(
        subset=[
            "site_id",
            "observation_time",
        ]
    )

    df["data_source"] = "moenv"
    df["dataset_name"] = "aqi"

    return df


def clean_weather_data(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    """清理中央氣象署逐時氣象資料。"""

    df = dataframe.copy()

    # ============================================================
    # 1. 檢查座標欄位
    # ============================================================
    coordinate_column = "GeoInfo_Coordinates"

    if coordinate_column not in df.columns:
        raise KeyError(
            f"氣象資料缺少 {coordinate_column} 欄位。"
        )

    # ============================================================
    # 2. 解析座標
    # ============================================================
    df[coordinate_column] = (
        df[coordinate_column]
        .apply(parse_coordinate_value)
    )

    df["latitude"] = (
        df[coordinate_column]
        .apply(
            lambda value: extract_wgs84_coordinate(
                value,
                "StationLatitude",
            )
        )
    )

    df["longitude"] = (
        df[coordinate_column]
        .apply(
            lambda value: extract_wgs84_coordinate(
                value,
                "StationLongitude",
            )
        )
    )

    # ============================================================
    # 3. 統一欄位名稱
    # ============================================================
    df = df.rename(
        columns={
            "StationId": "station_id",
            "StationName": "station_name",
            "ObsTime_DateTime": "observation_time",
            "GeoInfo_StationAltitude": "altitude",
            "GeoInfo_CountyName": "county",
            "GeoInfo_TownName": "town",
            "WeatherElement_Weather": "weather",
            "WeatherElement_Now_Precipitation": (
                "precipitation"
            ),
            "WeatherElement_WindDirection": (
                "wind_direction"
            ),
            "WeatherElement_WindSpeed": (
                "wind_speed"
            ),
            "WeatherElement_AirTemperature": (
                "temperature"
            ),
            "WeatherElement_RelativeHumidity": (
                "relative_humidity"
            ),
            "WeatherElement_AirPressure": (
                "air_pressure"
            ),
        }
    )

    # ============================================================
    # 4. 選擇需要保留的欄位
    # ============================================================
    selected_columns = [
        "station_id",
        "station_name",
        "observation_time",
        "county",
        "town",
        "latitude",
        "longitude",
        "altitude",
        "weather",
        "precipitation",
        "wind_direction",
        "wind_speed",
        "temperature",
        "relative_humidity",
        "air_pressure",
    ]

    missing_columns = [
        column
        for column in selected_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise KeyError(
            f"氣象資料缺少必要欄位：{missing_columns}"
        )

    df = df[selected_columns].copy()

    # ============================================================
    # 5. 清理 station_id
    # ============================================================
    df["station_id"] = (
        df["station_id"]
        .astype("string")
        .str.strip()
    )

    # ============================================================
    # 6. weather 轉成文字欄位
    # ============================================================
    df["weather"] = (
        df["weather"]
        .astype("string")
        .str.strip()
        .replace(
            {
                "-99": pd.NA,
                "": pd.NA,
            }
        )
    )

    # ============================================================
    # 7. 數值欄位轉型
    # ============================================================
    numeric_columns = [
        "latitude",
        "longitude",
        "altitude",
        "precipitation",
        "wind_direction",
        "wind_speed",
        "temperature",
        "relative_humidity",
        "air_pressure",
    ]

    for column in numeric_columns:
        # 無法轉成數字的內容直接變成 NaN
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

        # CWA 特殊缺失值 -99 改成 NaN
        df.loc[
            df[column] == -99,
            column,
        ] = float("nan")

        # 強制保持 float64
        df[column] = df[column].astype("float64")

    # ============================================================
    # 8. observation_time 轉成 datetime
    # ============================================================
    df["observation_time"] = pd.to_datetime(
        df["observation_time"],
        errors="coerce",
    )

    # ============================================================
    # 9. 移除必要識別欄位缺失的資料
    # ============================================================
    df = df.dropna(
        subset=[
            "station_id",
            "observation_time",
        ]
    )

    # ============================================================
    # 10. 去除重複測站 + 時間
    # ============================================================
    df = df.drop_duplicates(
        subset=[
            "station_id",
            "observation_time",
        ],
        keep="last",
    )

    # ============================================================
    # 11. 加入資料來源標記
    # ============================================================
    df["data_source"] = "cwa"
    df["dataset_name"] = "weather"

    # ============================================================
    # 12. 重設 index
    # ============================================================
    df = df.reset_index(drop=True)

    return df