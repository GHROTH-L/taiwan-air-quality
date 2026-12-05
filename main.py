from datetime import datetime

import pandas as pd
import requests
import urllib3

from src.bigquery_storage import (
    upsert_dataframe_to_bigquery,
)
from src.clean import (
    clean_aqi_data,
    clean_weather_data,
)
from src.fetch import (
    fetch_aqi_data,
    fetch_weather_data,
)
from src.history import append_history_data
from src.inspect import inspect_dataframe
from src.match import (
    add_mapping_quality_flags,
    create_station_mapping,
)
from src.merge import (
    merge_aqi_weather_data,
    print_merge_report,
)
from src.storage import (
    load_latest_raw_csv,
    save_dataframe,
)


PROJECT_ID = "pro-kayak-309307"
DATASET_ID = "air_quality"

BIGQUERY_MERGED_TABLE_ID = (
    f"{PROJECT_ID}."
    f"{DATASET_ID}."
    "aqi_weather_history"
)


# 暫時隱藏環境部 API 使用 verify=False 時產生的警告
urllib3.disable_warnings(
    urllib3.exceptions.InsecureRequestWarning
)


def process_aqi(
    current_time: str,
) -> pd.DataFrame | None:
    """
    取得、清理並儲存環境部 AQI 資料。

    成功時回傳清理後的 DataFrame；
    失敗時回傳 None。
    """

    print("\n" + "=" * 60)
    print("開始處理環境部 AQI 資料")
    print("=" * 60)

    try:
        # 1. 取得 API 原始資料
        aqi_records = fetch_aqi_data()

        aqi_dataframe = pd.json_normalize(
            aqi_records
        )

        print(
            f"AQI 成功取得 "
            f"{len(aqi_dataframe)} 筆資料"
        )

        # 2. 儲存原始資料
        raw_path = save_dataframe(
            dataframe=aqi_dataframe,
            data_stage="raw",
            agency_name="moenv",
            dataset_name="aqi",
            current_time=current_time,
        )

        print(
            f"AQI 原始資料已儲存至："
            f"{raw_path}"
        )

        # 3. 清理資料
        aqi_clean_dataframe = clean_aqi_data(
            aqi_dataframe
        )

        # 4. 檢查清理後資料
        inspect_dataframe(
            dataframe=aqi_clean_dataframe,
            dataframe_name="清理後環境部 AQI",
        )

        # 5. 儲存清理後資料
        processed_path = save_dataframe(
            dataframe=aqi_clean_dataframe,
            data_stage="processed",
            agency_name="moenv",
            dataset_name="aqi_clean",
            current_time=current_time,
        )

        print(
            f"AQI 清理資料已儲存至："
            f"{processed_path}"
        )

        return aqi_clean_dataframe

    except requests.exceptions.ConnectTimeout as error:
        print(
            "環境部 AQI API 建立連線逾時："
            f"{error}"
        )

    except requests.exceptions.ReadTimeout as error:
        print(
            "環境部 AQI API 讀取資料逾時："
            f"{error}"
        )

    except requests.exceptions.HTTPError as error:
        print(
            "環境部 AQI API HTTP 錯誤："
            f"{error}"
        )

    except requests.RequestException as error:
        print(
            "環境部 AQI API 呼叫失敗："
            f"{type(error).__name__}: {error}"
        )

    except KeyError as error:
        print(
            f"環境部 AQI 欄位錯誤：{error}"
        )

    except ValueError as error:
        print(
            f"環境部 AQI 資料錯誤：{error}"
        )

    except Exception as error:
        print(
            "環境部 AQI 發生未預期錯誤："
            f"{type(error).__name__}: {error}"
        )

    return None


def process_weather(
    current_time: str,
) -> pd.DataFrame | None:
    """
    取得、清理並儲存中央氣象署資料。

    API 失敗時，改讀取 data/raw 中最新的氣象 CSV。

    成功時回傳清理後的 DataFrame；
    完全失敗時回傳 None。
    """

    print("\n" + "=" * 60)
    print("開始處理中央氣象署資料")
    print("=" * 60)

    try:
        try:
            # 1. 優先取得 API 原始資料
            weather_records = fetch_weather_data()

            weather_dataframe = pd.json_normalize(
                weather_records,
                sep="_",
            )

            print(
                f"氣象 API 成功取得 "
                f"{len(weather_dataframe)} 筆資料"
            )

            # 2. API 成功時，儲存原始資料
            raw_path = save_dataframe(
                dataframe=weather_dataframe,
                data_stage="raw",
                agency_name="cwa",
                dataset_name="weather",
                current_time=current_time,
            )

            print(
                f"氣象原始資料已儲存至："
                f"{raw_path}"
            )

        except requests.RequestException as error:
            # API 無法使用時，讀取最近一次成功下載的 CSV
            print(
                "中央氣象署 API 暫時無法使用："
                f"{type(error).__name__}: {error}"
            )

            print(
                "準備改用本機最新的氣象原始資料。"
            )

            weather_dataframe = load_latest_raw_csv(
                agency_name="cwa",
                dataset_name="weather",
            )

        # 3. 清理資料
        weather_clean_dataframe = clean_weather_data(
            weather_dataframe
        )

        # 4. 檢查清理後資料
        inspect_dataframe(
            dataframe=weather_clean_dataframe,
            dataframe_name="清理後中央氣象署資料",
        )

        # 5. 儲存清理後資料
        processed_path = save_dataframe(
            dataframe=weather_clean_dataframe,
            data_stage="processed",
            agency_name="cwa",
            dataset_name="weather_clean",
            current_time=current_time,
        )

        print(
            f"氣象清理資料已儲存至："
            f"{processed_path}"
        )

        return weather_clean_dataframe

    except FileNotFoundError as error:
        print(
            "中央氣象署 API 無法使用，"
            "且找不到本機備用資料："
            f"{error}"
        )

    except KeyError as error:
        print(
            f"中央氣象署欄位錯誤：{error}"
        )

    except ValueError as error:
        print(
            f"中央氣象署資料錯誤：{error}"
        )

    except Exception as error:
        print(
            "中央氣象署發生未預期錯誤："
            f"{type(error).__name__}: {error}"
        )

    return None


def create_and_save_station_mapping(
    aqi_dataframe: pd.DataFrame,
    weather_dataframe: pd.DataFrame,
    current_time: str,
) -> pd.DataFrame | None:
    """
    建立 AQI 測站與最近氣象站的配對表，
    加入品質標記並儲存。
    """

    print("\n" + "=" * 60)
    print("開始建立測站配對表")
    print("=" * 60)

    try:
        station_mapping = create_station_mapping(
            aqi_dataframe=aqi_dataframe,
            weather_dataframe=weather_dataframe,
        )

        station_mapping = add_mapping_quality_flags(
            station_mapping
        )

        mapping_path = save_dataframe(
            dataframe=station_mapping,
            data_stage="processed",
            agency_name="station",
            dataset_name="mapping",
            current_time=current_time,
        )

        print(
            f"測站配對筆數："
            f"{len(station_mapping)}"
        )

        print(
            f"測站配對表已儲存至："
            f"{mapping_path}"
        )

        print("\n配對距離統計：")

        print(
            station_mapping["distance_km"]
            .describe()
            .round(3)
            .to_string()
        )

        if "distance_quality" in station_mapping.columns:
            print("\n距離品質分布：")

            print(
                station_mapping[
                    "distance_quality"
                ]
                .value_counts(dropna=False)
                .sort_index()
                .to_string()
            )

        if "road_station_flag" in station_mapping.columns:
            road_station_count = int(
                station_mapping[
                    "road_station_flag"
                ].sum()
            )

            print(
                f"\n道路型氣象站配對數："
                f"{road_station_count}"
            )

        if "county_match" in station_mapping.columns:
            county_mismatch_count = int(
                (
                    ~station_mapping[
                        "county_match"
                    ].fillna(False)
                ).sum()
            )

            print(
                f"跨縣市配對數："
                f"{county_mismatch_count}"
            )

        print("\n距離最遠的 10 筆配對：")

        display_columns = [
            "aqi_site_name",
            "aqi_county",
            "weather_station_name",
            "weather_county",
            "distance_km",
            "distance_quality",
            "road_station_flag",
            "county_match",
        ]

        existing_columns = [
            column
            for column in display_columns
            if column in station_mapping.columns
        ]

        print(
            station_mapping[
                existing_columns
            ]
            .sort_values(
                "distance_km",
                ascending=False,
            )
            .head(10)
            .to_string(index=False)
        )

        return station_mapping

    except Exception as error:
        print(
            "測站配對處理失敗："
            f"{type(error).__name__}: {error}"
        )

        return None


def merge_and_save_data(
    aqi_dataframe: pd.DataFrame,
    weather_dataframe: pd.DataFrame,
    station_mapping: pd.DataFrame,
    current_time: str,
) -> pd.DataFrame | None:
    """
    合併 AQI、測站配對與氣象資料，
    並儲存本次合併結果。
    """

    print("\n" + "=" * 60)
    print("開始合併 AQI 與氣象資料")
    print("=" * 60)

    try:
        merged_dataframe = merge_aqi_weather_data(
            aqi_dataframe=aqi_dataframe,
            weather_dataframe=weather_dataframe,
            station_mapping=station_mapping,
        )

        print_merge_report(
            merged_dataframe
        )

        merged_path = save_dataframe(
            dataframe=merged_dataframe,
            data_stage="processed",
            agency_name="aqi",
            dataset_name="weather_merged",
            current_time=current_time,
        )

        print(
            f"\n本次合併資料已儲存至："
            f"{merged_path}"
        )

        return merged_dataframe

    except Exception as error:
        print(
            "AQI 與氣象資料合併失敗："
            f"{type(error).__name__}: {error}"
        )

        return None


def write_merged_data_to_bigquery(
    merged_dataframe: pd.DataFrame,
) -> bool:
    """
    將合併後的 AQI 與氣象資料寫入 BigQuery。

    成功時回傳 True；
    失敗時回傳 False。
    """

    print("\n" + "=" * 60)
    print("開始寫入 BigQuery")
    print("=" * 60)

    try:
        upsert_dataframe_to_bigquery(
            dataframe=merged_dataframe,
            table_id=BIGQUERY_MERGED_TABLE_ID,
            unique_columns=[
                "site_id",
                "observation_time",
            ],
            partition_column="observation_time",
            cluster_columns=[
                "site_id",
            ],
        )

        print(
            "BigQuery 資料更新完成。"
        )

        return True

    except Exception as error:
        print(
            "BigQuery 寫入失敗："
            f"{type(error).__name__}: {error}"
        )

        print(
            "本機 CSV 歷史資料仍會繼續更新。"
        )

        return False


def update_history_data(
    aqi_dataframe: pd.DataFrame,
    weather_dataframe: pd.DataFrame,
    merged_dataframe: pd.DataFrame,
) -> None:
    """
    累積 AQI、氣象及合併資料的本機歷史紀錄。
    """

    print("\n" + "=" * 60)
    print("開始更新本機歷史資料")
    print("=" * 60)

    try:
        # AQI 歷史資料
        aqi_history = append_history_data(
            new_dataframe=aqi_dataframe,
            output_path=(
                "data/history/"
                "aqi_history.csv"
            ),
            unique_columns=[
                "site_id",
                "observation_time",
            ],
        )

        print(
            f"AQI 歷史資料總筆數："
            f"{len(aqi_history)}"
        )

        # 氣象歷史資料
        weather_history = append_history_data(
            new_dataframe=weather_dataframe,
            output_path=(
                "data/history/"
                "weather_history.csv"
            ),
            unique_columns=[
                "station_id",
                "observation_time",
            ],
        )

        print(
            f"氣象歷史資料總筆數："
            f"{len(weather_history)}"
        )

        # AQI 與氣象合併歷史資料
        merged_history = append_history_data(
            new_dataframe=merged_dataframe,
            output_path=(
                "data/history/"
                "aqi_weather_history.csv"
            ),
            unique_columns=[
                "site_id",
                "observation_time",
            ],
        )

        print(
            f"合併歷史資料總筆數："
            f"{len(merged_history)}"
        )

        if (
            "observation_time"
            in merged_history.columns
            and not merged_history.empty
        ):
            observation_time = pd.to_datetime(
                merged_history["observation_time"],
                errors="coerce",
            )

            print(
                "合併歷史資料時間範圍："
                f"{observation_time.min()}"
                " ～ "
                f"{observation_time.max()}"
            )

    except Exception as error:
        print(
            "本機歷史資料更新失敗："
            f"{type(error).__name__}: {error}"
        )


def main() -> None:
    """
    主程式流程：

    1. 取得並清理 AQI 資料
    2. 取得並清理氣象資料
    3. 建立測站空間配對
    4. 合併 AQI 與氣象資料
    5. 寫入 BigQuery
    6. 更新本機歷史資料
    """

    current_time = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    print("\n" + "=" * 60)
    print("臺灣空氣品質資料處理流程開始")
    print(f"執行時間：{current_time}")
    print("=" * 60)

    # 1. AQI
    aqi_clean_dataframe = process_aqi(
        current_time
    )

    # 2. 氣象
    weather_clean_dataframe = process_weather(
        current_time
    )

    # 任一來源完全失敗時，停止後續流程
    if (
        aqi_clean_dataframe is None
        or weather_clean_dataframe is None
    ):
        print(
            "\nAQI 或氣象資料處理失敗，"
            "本次不執行測站配對、資料合併、"
            "BigQuery 寫入與歷史累積。"
        )

        print("\n全部資料處理流程結束。")
        return

    # 3. 建立測站配對
    station_mapping = (
        create_and_save_station_mapping(
            aqi_dataframe=aqi_clean_dataframe,
            weather_dataframe=weather_clean_dataframe,
            current_time=current_time,
        )
    )

    if station_mapping is None:
        print(
            "\n測站配對失敗，"
            "本次不執行資料合併、"
            "BigQuery 寫入與歷史累積。"
        )

        print("\n全部資料處理流程結束。")
        return

    # 4. 合併兩個資料來源
    merged_dataframe = merge_and_save_data(
        aqi_dataframe=aqi_clean_dataframe,
        weather_dataframe=weather_clean_dataframe,
        station_mapping=station_mapping,
        current_time=current_time,
    )

    if merged_dataframe is None:
        print(
            "\n資料合併失敗，"
            "本次不寫入 BigQuery，"
            "也不更新歷史資料。"
        )

        print("\n全部資料處理流程結束。")
        return

    # 5. 寫入 BigQuery
    bigquery_success = write_merged_data_to_bigquery(
        merged_dataframe=merged_dataframe,
    )

    if not bigquery_success:
        print(
            "\n提醒：本次 BigQuery 寫入失敗，"
            "但會繼續更新本機 CSV。"
        )

    # 6. 更新本機歷史資料
    update_history_data(
        aqi_dataframe=aqi_clean_dataframe,
        weather_dataframe=weather_clean_dataframe,
        merged_dataframe=merged_dataframe,
    )

    print("\n" + "=" * 60)
    print("全部資料處理流程結束")
    print("=" * 60)


if __name__ == "__main__":
    main()