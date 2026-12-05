from pathlib import Path

import pandas as pd


def append_history_data(
    new_dataframe: pd.DataFrame,
    output_path: str | Path,
    unique_columns: list[str],
) -> pd.DataFrame:
    """
    將本次資料加入歷史資料集，並依指定欄位去除重複資料。

    Parameters
    ----------
    new_dataframe:
        本次取得及清理後的資料。

    output_path:
        歷史 CSV 儲存位置。

    unique_columns:
        判斷資料唯一性的欄位。
    """

    output_path = Path(output_path)

    missing_columns = [
        column
        for column in unique_columns
        if column not in new_dataframe.columns
    ]

    if missing_columns:
        raise KeyError(
            f"新資料缺少唯一鍵欄位："
            f"{missing_columns}"
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    new_df = new_dataframe.copy()

    # 需要固定成字串的 ID 欄位
    id_columns = [
        "site_id",
        "aqi_site_id",
        "station_id",
        "weather_station_id",
    ]

    # 新資料的 ID 欄位統一為字串
    for column in id_columns:
        if column in new_df.columns:
            new_df[column] = (
                new_df[column]
                .astype("string")
                .str.strip()
            )

    # 新資料的時間欄位統一為 datetime
    if "observation_time" in new_df.columns:
        new_df["observation_time"] = pd.to_datetime(
            new_df["observation_time"],
            errors="coerce",
        )

    if output_path.exists():
        history_df = pd.read_csv(
            output_path,
            encoding="utf-8-sig",
        )

        # 舊資料的 ID 欄位也統一為字串
        for column in id_columns:
            if column in history_df.columns:
                history_df[column] = (
                    history_df[column]
                    .astype("string")
                    .str.strip()
                )

        # 舊資料的時間欄位統一為 datetime
        if "observation_time" in history_df.columns:
            history_df["observation_time"] = pd.to_datetime(
                history_df["observation_time"],
                errors="coerce",
            )

        combined_df = pd.concat(
            [
                history_df,
                new_df,
            ],
            ignore_index=True,
        )

    else:
        combined_df = new_df

    combined_df = (
        combined_df
        .drop_duplicates(
            subset=unique_columns,
            keep="last",
        )
        .sort_values(unique_columns)
        .reset_index(drop=True)
    )

    combined_df.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig",
    )

    return combined_df