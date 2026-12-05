import pandas as pd

from src.bigquery_storage import (
    upsert_dataframe_to_bigquery,
)


HISTORY_FILE = (
    "data/history/aqi_weather_history.csv"
)

TABLE_ID = (
    "pro-kayak-309307."
    "air_quality."
    "aqi_weather_history"
)


def main() -> None:
    print("=" * 60)
    print("開始回補歷史資料至 BigQuery")
    print("=" * 60)

    dataframe = pd.read_csv(
        HISTORY_FILE,
        encoding="utf-8-sig",
    )

    print(
        f"本機歷史資料筆數："
        f"{len(dataframe)}"
    )

    if "observation_time" in dataframe.columns:
        dataframe[
            "observation_time"
        ] = pd.to_datetime(
            dataframe[
                "observation_time"
            ],
            errors="coerce",
        )

        print(
            "歷史資料時間範圍："
        )

        print(
            dataframe["observation_time"].min(),"～",dataframe["observation_time"].max(),
        )

    upsert_dataframe_to_bigquery(
        dataframe=dataframe,
        table_id=TABLE_ID,
        unique_columns=[
            "site_id",
            "observation_time",
        ],
        partition_column=(
            "observation_time"
        ),
        cluster_columns=[
            "site_id",
        ],
    )

    print("=" * 60)
    print("歷史資料回補完成")
    print("=" * 60)


if __name__ == "__main__":
    main()