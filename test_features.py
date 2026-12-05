import pandas as pd
from google.cloud import bigquery

from src.features import PM25_MODEL_FEATURE_COLUMNS, create_pm25_features


PROJECT_ID = "pro-kayak-309307"

TABLE_ID = (
    "pro-kayak-309307."
    "air_quality."
    "aqi_weather_history"
)


def main():

    # ============================================================
    # 1. 從 BigQuery 讀資料
    # ============================================================
    client = bigquery.Client(
        project=PROJECT_ID
    )

    query = f"""
    SELECT site_id, site_name, observation_time, pm25
    FROM `{TABLE_ID}`
    ORDER BY observation_time, site_id
    """

    df = (
        client.query(query)
        .to_dataframe(create_bqstorage_client=False)
    )

    print("=" * 60)
    print("原始資料")
    print("=" * 60)

    print(
        f"資料筆數：{len(df)}"
    )

    print(
        f"時間範圍："
        f"{df['observation_time'].min()} "
        f"～ "
        f"{df['observation_time'].max()}"
    )

    # ============================================================
    # 2. 建立 features
    # ============================================================
    feature_df = (
        create_pm25_features(df)
    )

    print()
    print("=" * 60)
    print("特徵建立完成")
    print("=" * 60)

    print(
        f"特徵資料筆數："
        f"{len(feature_df)}"
    )

    # ============================================================
    # 3. 找一個有較多資料的測站
    # ============================================================
    site_counts = (
        feature_df
        .groupby("site_id")
        .size()
        .sort_values(
            ascending=False
        )
    )

    test_site_id = (
        site_counts.index[0]
    )

    print(
        f"測試測站 site_id："
        f"{test_site_id}"
    )

    # ============================================================
    # 4. 顯示該測站最近資料
    # ============================================================
    test_df = (
        feature_df[
            feature_df["site_id"]
            == test_site_id
        ]
        .sort_values(
            "observation_time"
        )
        .tail(30)
    )

    columns_to_show = ["site_id", "site_name", "observation_time",
                       *PM25_MODEL_FEATURE_COLUMNS, "target_pm25_1h"]

    existing_columns = [
        column
        for column in columns_to_show
        if column in test_df.columns
    ]

    print()
    print("=" * 60)
    print("最近 30 筆特徵")
    print("=" * 60)

    print(
        test_df[
            existing_columns
        ].to_string(
            index=False
        )
    )

    # ============================================================
    # 5. 檢查缺失值數量
    # ============================================================
    feature_columns = [*PM25_MODEL_FEATURE_COLUMNS, "target_pm25_1h"]

    print()
    print("=" * 60)
    print("特徵缺失值統計")
    print("=" * 60)

    for column in feature_columns:
        if column in feature_df.columns:

            missing_count = (
                feature_df[column]
                .isna()
                .sum()
            )

            print(
                f"{column}: "
                f"{missing_count}"
            )


if __name__ == "__main__":
    main()