from pathlib import Path

import pandas as pd


history_files = [
    (
        Path("data/history/aqi_history.csv"),
        ["site_id", "observation_time"],
    ),
    (
        Path("data/history/weather_history.csv"),
        ["station_id", "observation_time"],
    ),
    (
        Path("data/history/aqi_weather_history.csv"),
        ["site_id", "observation_time"],
    ),
]


id_columns = [
    "site_id",
    "aqi_site_id",
    "station_id",
    "weather_station_id",
]


for file_path, unique_columns in history_files:

    if not file_path.exists():
        print(f"找不到：{file_path}")
        continue

    df = pd.read_csv(
        file_path,
        encoding="utf-8-sig",
    )

    original_count = len(df)

    for column in id_columns:
        if column in df.columns:
            df[column] = (
                df[column]
                .astype("string")
                .str.strip()
            )

    if "observation_time" in df.columns:
        df["observation_time"] = pd.to_datetime(
            df["observation_time"],
            errors="coerce",
        )

    df = (
        df
        .drop_duplicates(
            subset=unique_columns,
            keep="last",
        )
        .sort_values(unique_columns)
        .reset_index(drop=True)
    )

    df.to_csv(
        file_path,
        index=False,
        encoding="utf-8-sig",
    )

    print(
        f"{file_path}: "
        f"{original_count} → {len(df)}"
    )