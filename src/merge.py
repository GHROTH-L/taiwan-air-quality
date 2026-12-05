#把三份資料合併再一起
#cwa moenv 以及station_mapping
import pandas as pd


def standardize_observation_time(
    dataframe: pd.DataFrame,
    time_column: str = "observation_time",
) -> pd.DataFrame:
    """
    統一觀測時間格式。

    處理內容：
    - 轉成 datetime
    - 移除時區資訊
    - 對齊到整點
    """

    df = dataframe.copy()

    if time_column not in df.columns:
        raise KeyError(
            f"資料缺少時間欄位：{time_column}"
        )

    df[time_column] = pd.to_datetime(
        df[time_column],
        errors="coerce",
    )

    # 若時間具有時區，移除時區但保留當地時間
    if isinstance(
        df[time_column].dtype,
        pd.DatetimeTZDtype,
    ):
        df[time_column] = (
            df[time_column]
            .dt.tz_localize(None)
        )

    # 對齊整點
    df[time_column] = (
        df[time_column]
        .dt.floor("h")
    )

    return df


def merge_aqi_with_station_mapping(
    aqi_dataframe: pd.DataFrame,
    station_mapping: pd.DataFrame,
) -> pd.DataFrame:
    """
    把 AQI 資料加上最近氣象站的資訊。
    """

    required_aqi_columns = {
        "site_id",
        "observation_time",
    }

    required_mapping_columns = {
        "aqi_site_id",
        "weather_station_id",
        "weather_station_name",
        "distance_km",
    }

    missing_aqi_columns = (
        required_aqi_columns
        - set(aqi_dataframe.columns)
    )

    missing_mapping_columns = (
        required_mapping_columns
        - set(station_mapping.columns)
    )

    if missing_aqi_columns:
        raise KeyError(
            f"AQI 資料缺少欄位："
            f"{sorted(missing_aqi_columns)}"
        )

    if missing_mapping_columns:
        raise KeyError(
            f"測站配對資料缺少欄位："
            f"{sorted(missing_mapping_columns)}"
        )

    mapping_columns = [
        "aqi_site_id",
        "weather_station_id",
        "weather_station_name",
        "distance_km",
    ]

    optional_columns = [
        "county_match",
        "distance_quality",
        "distance_warning_flag",
        "road_station_flag",
    ]

    for column in optional_columns:
        if column in station_mapping.columns:
            mapping_columns.append(column)

    mapping_df = (
        station_mapping[mapping_columns]
        .drop_duplicates(
            subset=["aqi_site_id"]
        )
    )

    merged_df = aqi_dataframe.merge(
        mapping_df,
        how="left",
        left_on="site_id",
        right_on="aqi_site_id",
        validate="many_to_one",
    )

    return merged_df


def merge_aqi_weather_data(
    aqi_dataframe: pd.DataFrame,
    weather_dataframe: pd.DataFrame,
    station_mapping: pd.DataFrame,
) -> pd.DataFrame:
    """
    合併 AQI、測站配對及氣象資料。

    合併鍵：
    - weather_station_id
    - observation_time
    """

    aqi_df = standardize_observation_time(
        aqi_dataframe
    )

    weather_df = standardize_observation_time(
        weather_dataframe
    )

    aqi_with_mapping = (
        merge_aqi_with_station_mapping(
            aqi_dataframe=aqi_df,
            station_mapping=station_mapping,
        )
    )

    required_weather_columns = {
        "station_id",
        "observation_time",
    }

    missing_weather_columns = (
        required_weather_columns
        - set(weather_df.columns)
    )

    if missing_weather_columns:
        raise KeyError(
            f"氣象資料缺少欄位："
            f"{sorted(missing_weather_columns)}"
        )

    # 避免氣象欄位和 AQI 欄位名稱衝突
    weather_df = weather_df.rename(
        columns={
            "station_id": "weather_station_id",
            "station_name": "weather_station_name_source",
            "county": "weather_county_source",
            "latitude": "weather_latitude_source",
            "longitude": "weather_longitude_source",
            "wind_speed": "weather_wind_speed",
            "wind_direction": "weather_wind_direction",
        }
    )

    # 每個氣象站每個小時只保留一筆
    weather_df = weather_df.drop_duplicates(
        subset=[
            "weather_station_id",
            "observation_time",
        ]
    )

    merged_df = aqi_with_mapping.merge(
        weather_df,
        how="left",
        on=[
            "weather_station_id",
            "observation_time",
        ],
        validate="many_to_one",
        indicator=True,
    )

    merged_df["weather_match_flag"] = (
        merged_df["_merge"] == "both"
    )

    merged_df = merged_df.drop(
        columns=["_merge"]
    )

    return merged_df


def print_merge_report(
    merged_dataframe: pd.DataFrame,
) -> None:
    """
    印出資料合併結果摘要。
    """

    total_rows = len(merged_dataframe)

    matched_rows = int(
        merged_dataframe[
            "weather_match_flag"
        ].sum()
    )

    unmatched_rows = (
        total_rows - matched_rows
    )

    match_rate = (
        matched_rows / total_rows * 100
        if total_rows > 0
        else 0
    )

    print("\n" + "=" * 60)
    print("AQI 與氣象資料合併報告")
    print("=" * 60)

    print(f"總資料筆數：{total_rows}")
    print(f"成功配對筆數：{matched_rows}")
    print(f"未成功配對筆數：{unmatched_rows}")
    print(f"配對率：{match_rate:.2f}%")

    print("\n未成功配對的 AQI 測站：")

    unmatched_stations = (
        merged_dataframe.loc[
            ~merged_dataframe[
                "weather_match_flag"
            ],
            [
                "site_id",
                "site_name",
                "weather_station_id",
                "observation_time",
            ],
        ]
        .drop_duplicates()
    )

    if unmatched_stations.empty:
        print("沒有未配對資料。")
    else:
        print(
            unmatched_stations
            .to_string(index=False)
        )