from __future__ import annotations

import pandas as pd


def create_pm25_features(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    """
    建立 PM2.5 預測使用的特徵。

    目前目標：
    使用時間 t 及過去的資訊，
    預測同一測站 t+1 小時的 PM2.5。

    注意：
    lag 必須是真正的「前 N 小時」，
    不能只是前一筆資料。
    """

    df = dataframe.copy()

    # ============================================================
    # 1. 檢查必要欄位
    # ============================================================
    required_columns = [
        "site_id",
        "observation_time",
        "pm25",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise KeyError(
            f"建立 PM2.5 特徵時缺少必要欄位："
            f"{missing_columns}"
        )

    # ============================================================
    # 2. 基本型別整理
    # ============================================================
    df["site_id"] = (
        df["site_id"]
        .astype("string")
        .str.strip()
    )

    df["observation_time"] = pd.to_datetime(
        df["observation_time"],
        errors="coerce",
    )

    df["pm25"] = pd.to_numeric(
        df["pm25"],
        errors="coerce",
    )

    # ============================================================
    # 3. 移除沒有基本識別資訊的資料
    # ============================================================
    df = df.dropna(
        subset=[
            "site_id",
            "observation_time",
        ]
    )

    # ============================================================
    # 4. 去除同測站、同時間的重複資料
    # ============================================================
    df = df.drop_duplicates(
        subset=[
            "site_id",
            "observation_time",
        ],
        keep="last",
    )

    # ============================================================
    # 5. 依測站、時間排序
    # ============================================================
    df = (
        df.sort_values(
            [
                "site_id",
                "observation_time",
            ]
        )
        .reset_index(drop=True)
    )

    # ============================================================
    # 6. 建立真正的 hourly lag features
    #
    # 不是單純 shift(1)，
    # 而是用 observation_time 對應真正前 N 小時。
    # ============================================================
    lag_hours = [
    1,
    2,
    3,
    4,
    5,
    6,
    12,
    24,
    ]

    base_pm25 = df[
        [
            "site_id",
            "observation_time",
            "pm25",
        ]
    ].copy()

    for lag in lag_hours:

        lag_dataframe = base_pm25.copy()

        # 將過去資料的時間往未來移 lag 小時
        # 例如：
        # 14:00 + 1h = 15:00
        # 所以 14:00 PM2.5 就會成為
        # 15:00 的 pm25_lag_1
        lag_dataframe["observation_time"] = (
            lag_dataframe["observation_time"]
            + pd.Timedelta(hours=lag)
        )

        lag_dataframe = lag_dataframe.rename(
            columns={
                "pm25": f"pm25_lag_{lag}"
            }
        )

        df = df.merge(
            lag_dataframe,
            on=[
                "site_id",
                "observation_time",
            ],
            how="left",
        )

    # ============================================================
    # 7. Rolling features
    #
    # 這裡使用 lag 欄位計算，
    # 避免將未來資訊放進特徵。
    # ============================================================
    df["pm25_roll_mean_3"] = (
        df[
            [
                "pm25_lag_1",
                "pm25_lag_2",
                "pm25_lag_3",
            ]
        ]
        .mean(
            axis=1,
            skipna=False,
        )
    )

    df["pm25_roll_mean_6"] = (
        df[
        [
            "pm25_lag_1",
            "pm25_lag_2",
            "pm25_lag_3",
            "pm25_lag_4",
            "pm25_lag_5",
            "pm25_lag_6",
        ]
    ]
        .mean(
            axis=1,
            skipna=False,
        )
    )

    # ============================================================
    # 8. 氣象欄位轉成 numeric
    # ============================================================
    weather_numeric_columns = [
        "temperature",
        "relative_humidity",
        "weather_wind_speed",
        "weather_wind_direction",
        "precipitation",
        "air_pressure",
    ]

    for column in weather_numeric_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(
                df[column],
                errors="coerce",
            )

    # ============================================================
    # 9. 時間特徵
    # ============================================================
    df["hour"] = (
        df["observation_time"].dt.hour
    )

    df["day_of_week"] = (
        df["observation_time"].dt.dayofweek
    )

    df["month"] = (
        df["observation_time"].dt.month
    )

    # ============================================================
    # 10. 建立 t+1 小時 target
    #
    # 同樣用真正的時間進行 matching，
    # 不能只用 shift(-1)。
    # ============================================================
    target_dataframe = base_pm25.copy()

    # 例如：
    # 16:00 PM2.5
    # 要成為 15:00 這列的 target
    target_dataframe["observation_time"] = (
        target_dataframe["observation_time"]
        - pd.Timedelta(hours=1)
    )

    target_dataframe = target_dataframe.rename(
        columns={
            "pm25": "target_pm25_1h"
        }
    )

    df = df.merge(
        target_dataframe,
        on=[
            "site_id",
            "observation_time",
        ],
        how="left",
    )

    # ============================================================
    # 11. 最後排序
    # ============================================================
    df = (
        df.sort_values(
            [
                "observation_time",
                "site_id",
            ]
        )
        .reset_index(drop=True)
    )

    return df


PM25_MODEL_FEATURE_COLUMNS = ["pm25", "pm25_lag_1", "pm25_lag_2"]
