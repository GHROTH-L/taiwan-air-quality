from pathlib import Path

import pandas as pd


def save_dataframe(
    dataframe: pd.DataFrame,
    data_stage: str,
    agency_name: str,
    dataset_name: str,
    current_time: str,
) -> Path:
    """儲存 DataFrame。"""

    output_directory = (
        Path("data")
        / data_stage
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    filename = (
        f"{agency_name}_"
        f"{dataset_name}_"
        f"{current_time}.csv"
    )

    output_path = output_directory / filename

    dataframe.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig",
    )

    return output_path


def load_latest_raw_csv(
    agency_name: str,
    dataset_name: str,
) -> pd.DataFrame:
    """讀取指定來源最新的原始 CSV。"""

    raw_directory = Path("data/raw")

    file_pattern = (
        f"{agency_name}_"
        f"{dataset_name}_"
        "*.csv"
    )

    matching_files = list(
        raw_directory.glob(file_pattern)
    )

    if not matching_files:
        raise FileNotFoundError(
            f"找不到符合 {file_pattern} 的檔案。"
        )

    latest_file = max(
        matching_files,
        key=lambda path: path.stat().st_mtime,
    )

    print(f"改用本機最新資料：{latest_file}")

    return pd.read_csv(
        latest_file,
        encoding="utf-8-sig",
    )