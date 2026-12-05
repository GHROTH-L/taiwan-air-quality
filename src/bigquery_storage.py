from __future__ import annotations

import uuid

import pandas as pd
from google.api_core.exceptions import NotFound
from google.cloud import bigquery


def prepare_dataframe_for_bigquery(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    """
    將 DataFrame 整理成適合寫入 BigQuery 的格式。
    """

    df = dataframe.copy()

    # ID 欄位統一使用字串
    id_columns = [
        "site_id",
        "aqi_site_id",
        "station_id",
        "weather_station_id",
    ]

    for column in id_columns:
        if column in df.columns:
            df[column] = (
                df[column]
                .astype("string")
                .str.strip()
            )

    # weather 欄位統一使用字串
    if "weather" in df.columns:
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

    # 氣象數值欄位統一轉成 float64
    weather_numeric_columns = [
        "precipitation",
        "weather_wind_direction",
        "weather_wind_speed",
        "temperature",
        "relative_humidity",
        "air_pressure",
    ]

    for column in weather_numeric_columns:
        if column not in df.columns:
            continue

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

        # CWA 特殊缺失值 -99 統一轉成 NaN
        df.loc[
            df[column] == -99,
            column,
        ] = float("nan")

        df[column] = df[column].astype("float64")

    # observation_time 統一轉成 datetime
    if "observation_time" in df.columns:
        df["observation_time"] = pd.to_datetime(
            df["observation_time"],
            errors="coerce",
        )

        # 如果帶時區，統一轉成 UTC
        if isinstance(
            df["observation_time"].dtype,
            pd.DatetimeTZDtype,
        ):
            df["observation_time"] = (
                df["observation_time"]
                .dt.tz_convert("UTC")
            )

    # category 欄位轉成 string
    category_columns = df.select_dtypes(
        include=["category"]
    ).columns

    for column in category_columns:
        df[column] = (
            df[column]
            .astype("string")
        )

    return df


def validate_unique_columns(
    dataframe: pd.DataFrame,
    unique_columns: list[str],
) -> None:
    """
    確認唯一鍵欄位存在，且不含空值。
    """

    missing_columns = [
        column
        for column in unique_columns
        if column not in dataframe.columns
    ]

    if missing_columns:
        raise KeyError(
            f"DataFrame 缺少唯一鍵欄位："
            f"{missing_columns}"
        )

    null_key_rows = dataframe[
        unique_columns
    ].isna().any(axis=1)

    if null_key_rows.any():
        null_count = int(
            null_key_rows.sum()
        )

        raise ValueError(
            f"唯一鍵欄位存在空值，"
            f"共 {null_count} 筆。"
        )


def parse_table_id(
    table_id: str,
) -> tuple[str, str, str]:
    """
    解析完整 BigQuery table ID。

    格式：
    project_id.dataset_id.table_name
    """

    table_parts = table_id.split(".")

    if len(table_parts) != 3:
        raise ValueError(
            "table_id 格式錯誤，必須為："
            "project_id.dataset_id.table_name"
        )

    project_id, dataset_id, table_name = (
        table_parts
    )

    return (
        project_id,
        dataset_id,
        table_name,
    )


def create_destination_table_if_not_exists(
    client: bigquery.Client,
    dataframe: pd.DataFrame,
    table_id: str,
    partition_column: str | None = None,
    cluster_columns: list[str] | None = None,
) -> bool:
    """
    若正式資料表不存在，使用實際資料建立並寫入。

    回傳：
    - True：本次已建立正式表並寫入資料
    - False：正式表原本已存在
    """

    try:
        client.get_table(table_id)

        print(
            f"BigQuery 正式表已存在："
            f"{table_id}"
        )

        return False

    except NotFound:
        pass

    if (
        partition_column is not None
        and partition_column not in dataframe.columns
    ):
        raise KeyError(
            f"分區欄位不存在："
            f"{partition_column}"
        )

    if cluster_columns:
        missing_cluster_columns = [
            column
            for column in cluster_columns
            if column not in dataframe.columns
        ]

        if missing_cluster_columns:
            raise KeyError(
                f"分群欄位不存在："
                f"{missing_cluster_columns}"
            )

    job_config = bigquery.LoadJobConfig(
        write_disposition=(
            bigquery.WriteDisposition.WRITE_EMPTY
        ),
    )

    if partition_column:
        job_config.time_partitioning = (
            bigquery.TimePartitioning(
                type_=(
                    bigquery.TimePartitioningType.DAY
                ),
                field=partition_column,
            )
        )

    if cluster_columns:
        job_config.clustering_fields = (
            cluster_columns
        )

    load_job = client.load_table_from_dataframe(
        dataframe=dataframe,
        destination=table_id,
        job_config=job_config,
    )

    load_job.result()

    created_table = client.get_table(
        table_id
    )

    print(
        f"BigQuery 正式表建立完成："
        f"{table_id}"
    )

    print(
        f"首次寫入筆數："
        f"{len(dataframe)}"
    )

    print(
        f"正式表目前總筆數："
        f"{created_table.num_rows}"
    )

    return True


def validate_destination_schema(
    dataframe: pd.DataFrame,
    destination_table: bigquery.Table,
) -> list[str]:
    """
    檢查 DataFrame 欄位是否都存在於正式表。

    回傳正式表與 DataFrame 共有的欄位。
    """

    destination_columns = [
        field.name
        for field in destination_table.schema
    ]

    dataframe_columns = list(
        dataframe.columns
    )

    missing_destination_columns = [
        column
        for column in dataframe_columns
        if column not in destination_columns
    ]

    if missing_destination_columns:
        raise ValueError(
            "正式表缺少以下欄位："
            f"{missing_destination_columns}。"
            "請先調整正式表 schema。"
        )

    common_columns = [
        column
        for column in destination_columns
        if column in dataframe_columns
    ]

    return common_columns

def cast_dataframe_to_bigquery_schema(
    dataframe: pd.DataFrame,
    schema: list[bigquery.SchemaField],
) -> pd.DataFrame:
    """
    依 BigQuery 正式表 schema，
    將 DataFrame 欄位轉成對應型別。
    """

    df = dataframe.copy()

    for field in schema:
        column = field.name

        if column not in df.columns:
            continue

        field_type = field.field_type.upper()

        try:
            if field_type in {
                "INTEGER",
                "INT64",
            }:
                df[column] = pd.to_numeric(
                    df[column],
                    errors="raise",
                ).astype("Int64")

            elif field_type in {
                "FLOAT",
                "FLOAT64",
                "NUMERIC",
                "BIGNUMERIC",
            }:
                df[column] = pd.to_numeric(
                    df[column],
                    errors="raise",
                ).astype("float64")

            elif field_type in {
                "STRING",
                "GEOGRAPHY",
                "JSON",
            }:
                df[column] = (
                    df[column]
                    .astype("string")
                )

            elif field_type == "BOOLEAN":
                boolean_mapping = {
                    True: True,
                    False: False,
                    1: True,
                    0: False,
                    "1": True,
                    "0": False,
                    "true": True,
                    "false": False,
                    "True": True,
                    "False": False,
                }

                df[column] = (
                    df[column]
                    .map(boolean_mapping)
                    .astype("boolean")
                )

            elif field_type == "TIMESTAMP":
                df[column] = pd.to_datetime(
                    df[column],
                    errors="raise",
                    utc=True,
                )

            elif field_type == "DATETIME":
                datetime_values = pd.to_datetime(
                    df[column],
                    errors="raise",
                )

                if isinstance(
                    datetime_values.dtype,
                    pd.DatetimeTZDtype,
                ):
                    datetime_values = (
                        datetime_values
                        .dt.tz_localize(None)
                    )

                df[column] = datetime_values

            elif field_type == "DATE":
                df[column] = pd.to_datetime(
                    df[column],
                    errors="raise",
                ).dt.date

        except Exception as error:
            sample_values = (
                df[column]
                .dropna()
                .astype(str)
                .head(10)
                .tolist()
            )

            raise ValueError(
                f"欄位 {column} 無法轉成 "
                f"BigQuery 型別 {field_type}。"
                f"範例值：{sample_values}。"
                f"原始錯誤：{error}"
            ) from error

    return df


def create_staging_table(
    client: bigquery.Client,
    dataframe: pd.DataFrame,
    destination_table: bigquery.Table,
    staging_table_id: str,
) -> None:
    """
    使用正式表 schema 建立並寫入 staging table。
    """

    staging_dataframe = (
        cast_dataframe_to_bigquery_schema(
            dataframe=dataframe,
            schema=destination_table.schema,
        )
    )

    staging_job_config = (
        bigquery.LoadJobConfig(
            schema=destination_table.schema,
            write_disposition=(
                bigquery.WriteDisposition
                .WRITE_TRUNCATE
            ),
        )
    )

    staging_job = (
        client.load_table_from_dataframe(
            dataframe=staging_dataframe,
            destination=staging_table_id,
            job_config=staging_job_config,
        )
    )

    staging_job.result()

    print(
        f"暫存表寫入完成："
        f"{staging_table_id}"
    )


def build_merge_sql(
    table_id: str,
    staging_table_id: str,
    unique_columns: list[str],
    common_columns: list[str],
) -> str:
    """
    建立 BigQuery MERGE SQL。
    """

    on_conditions = [
        f"T.`{column}` = S.`{column}`"
        for column in unique_columns
    ]

    update_columns = [
        column
        for column in common_columns
        if column not in unique_columns
    ]

    update_statements = [
        f"T.`{column}` = S.`{column}`"
        for column in update_columns
    ]

    insert_column_sql = ", ".join(
        f"`{column}`"
        for column in common_columns
    )

    insert_value_sql = ", ".join(
        f"S.`{column}`"
        for column in common_columns
    )

    merge_sql_parts = [
        f"""
MERGE `{table_id}` AS T
USING `{staging_table_id}` AS S
ON {" AND ".join(on_conditions)}
"""
    ]

    if update_statements:
        merge_sql_parts.append(
            f"""
WHEN MATCHED THEN
    UPDATE SET
        {", ".join(update_statements)}
"""
        )

    merge_sql_parts.append(
        f"""
WHEN NOT MATCHED THEN
    INSERT ({insert_column_sql})
    VALUES ({insert_value_sql})
"""
    )

    return "\n".join(
        merge_sql_parts
    )


def upsert_dataframe_to_bigquery(
    dataframe: pd.DataFrame,
    table_id: str,
    unique_columns: list[str],
    partition_column: str | None = None,
    cluster_columns: list[str] | None = None,
) -> None:
    """
    使用 staging table 與 MERGE，
    將 DataFrame upsert 至 BigQuery 正式表。

    相同唯一鍵：
        UPDATE

    不同唯一鍵：
        INSERT
    """

    if dataframe.empty:
        print(
            f"DataFrame 為空，略過寫入："
            f"{table_id}"
        )
        return

    project_id, dataset_id, table_name = (
        parse_table_id(table_id)
    )

    df = prepare_dataframe_for_bigquery(
        dataframe
    )

    validate_unique_columns(
        dataframe=df,
        unique_columns=unique_columns,
    )

    # staging 來源內同一唯一鍵只能保留一筆
    df = (
        df.drop_duplicates(
            subset=unique_columns,
            keep="last",
        )
        .reset_index(drop=True)
    )

    client = bigquery.Client(
        project=project_id
    )

    table_created = (
        create_destination_table_if_not_exists(
            client=client,
            dataframe=df,
            table_id=table_id,
            partition_column=partition_column,
            cluster_columns=cluster_columns,
        )
    )

    # 第一次已直接建立正式表並寫入資料
    if table_created:
        return

    destination_table = client.get_table(
        table_id
    )

    common_columns = (
        validate_destination_schema(
            dataframe=df,
            destination_table=destination_table,
        )
    )

    staging_table_name = (
        f"{table_name}_staging_"
        f"{uuid.uuid4().hex[:8]}"
    )

    staging_table_id = (
        f"{project_id}."
        f"{dataset_id}."
        f"{staging_table_name}"
    )

    try:
        create_staging_table(
            client=client,
            dataframe=df,
            destination_table=destination_table,
            staging_table_id=staging_table_id,
        )

        merge_sql = build_merge_sql(
            table_id=table_id,
            staging_table_id=staging_table_id,
            unique_columns=unique_columns,
            common_columns=common_columns,
        )

        query_job = client.query(
            merge_sql
        )

        query_job.result()

        final_table = client.get_table(
            table_id
        )

        print(
            f"BigQuery MERGE 完成："
            f"{table_id}"
        )

        print(
            f"本次來源筆數："
            f"{len(df)}"
        )

        print(
            f"正式表目前總筆數："
            f"{final_table.num_rows}"
        )

    finally:
        client.delete_table(
            staging_table_id,
            not_found_ok=True,
        )

        print(
            f"暫存表已刪除："
            f"{staging_table_id}"
        )