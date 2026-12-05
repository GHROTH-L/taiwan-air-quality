import pandas as pd


def inspect_dataframe(
    dataframe: pd.DataFrame,
    dataframe_name: str,
) -> None:
    """顯示 DataFrame 的基本資訊。"""

    print("\n" + "=" * 60)
    print(f"{dataframe_name} 資料檢查")
    print("=" * 60)

    print(f"資料形狀：{dataframe.shape}")
    print(f"資料筆數：{len(dataframe)}")
    print(f"欄位數量：{len(dataframe.columns)}")

    print("\n欄位名稱：")

    for index, column in enumerate(
        dataframe.columns,
        start=1,
    ):
        print(f"{index}. {column}")

    print("\n資料型態：")
    dataframe.info()

    print("\n前五筆資料：")
    print(dataframe.head().to_string())

    print("\n缺值數量：")
    print(
        dataframe.isna()
        .sum()
        .sort_values(ascending=False)
        .to_string()
    )