import numpy as np
import pandas as pd
from google.cloud import bigquery
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.features import PM25_MODEL_FEATURE_COLUMNS as FEATURE_COLUMNS
from src.features import create_pm25_features


PROJECT_ID = "pro-kayak-309307"
TABLE_ID = f"{PROJECT_ID}.air_quality.aqi_weather_history"
TARGET_COLUMN = "target_pm25_1h"
START_TIME = pd.Timestamp("2026-10-01")
WARMUP = pd.Timedelta(weeks=3)
TEST_WINDOW = pd.Timedelta(weeks=1)
FORECAST_HORIZON = pd.Timedelta(hours=1)


def fit_model(train: pd.DataFrame) -> GradientBoostingRegressor:
    model = GradientBoostingRegressor(random_state=42)
    model.fit(train[FEATURE_COLUMNS], train[TARGET_COLUMN])
    return model


def evaluate(actual: pd.Series, predicted: pd.Series) -> dict:
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "R2": r2_score(actual, predicted),
    }


def run_backtest(data: pd.DataFrame) -> None:
    """每週用累積資料重訓，訓練目標的觀測時點早於測試起點。"""
    observed = data["observation_time"]
    folds = []
    window_start = START_TIME + WARMUP
    while window_start <= observed.max():
        window_end = window_start + TEST_WINDOW
        train = data.loc[observed + FORECAST_HORIZON < window_start]
        test = data.loc[(observed >= window_start) & (observed < window_end)]
        if not train.empty and not test.empty:
            fold = test[["observation_time", "pm25", TARGET_COLUMN]].copy()
            fold["prediction"] = fit_model(train).predict(test[FEATURE_COLUMNS])
            folds.append(fold)
            print(
                f"{window_start.date()} 起｜訓練 {len(train):,} 筆｜測試 {len(test):,} 筆｜"
                f"MAE {mean_absolute_error(fold[TARGET_COLUMN], fold['prediction']):.3f}"
            )
        window_start = window_end

    if not folds:
        raise ValueError("資料不足，無法執行每週回測。")

    predictions = pd.concat(folds, ignore_index=True)
    actual = predictions[TARGET_COLUMN]
    scores = pd.DataFrame.from_dict(
        {
            "Gradient Boosting": evaluate(actual, predictions["prediction"]),
            "沿用當下濃度": evaluate(actual, predictions["pm25"]),
        },
        orient="index",
    )
    print(f"\n合併回測 {len(predictions):,} 筆")
    print(scores.to_string(float_format=lambda value: f"{value:.3f}"))


def forecast_latest(
    features: pd.DataFrame,
    labelled: pd.DataFrame,
    observation_time: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """用指定時點或最新時點的三筆連續觀測預測下一小時。"""
    latest = features["observation_time"].max() if observation_time is None else observation_time
    test = features.loc[features["observation_time"].eq(latest)].dropna(
        subset=FEATURE_COLUMNS
    ).copy()
    train = labelled.loc[labelled["observation_time"] + FORECAST_HORIZON <= latest]
    if test.empty or train.empty:
        return test.iloc[0:0].assign(forecast_time=pd.NaT, next_pm25=np.nan)

    test["forecast_time"] = latest + FORECAST_HORIZON
    test["next_pm25"] = fit_model(train).predict(test[FEATURE_COLUMNS]).clip(min=0)
    return test


def print_latest_forecast(forecast: pd.DataFrame) -> None:
    if forecast.empty:
        print("\n最新觀測時點的特徵或訓練資料不足，無法預測。")
        return

    forecast = forecast.assign(change=forecast["next_pm25"] - forecast["pm25"])
    print(
        f"\n觀測 {forecast['observation_time'].iat[0]}｜"
        f"預測 {forecast['forecast_time'].iat[0]}｜{len(forecast)} 站"
    )
    columns = {
        "site_name": "測站",
        "pm25": "當下 PM2.5",
        "next_pm25": "下一小時 PM2.5",
        "change": "預測升降",
    }
    print(forecast.sort_values("site_name")[list(columns)].rename(columns=columns).to_string(
        index=False, float_format=lambda value: f"{value:.2f}"
    ))


def load_forecast_history() -> pd.DataFrame:
    client = bigquery.Client(project=PROJECT_ID)
    query = f"""
    SELECT site_id, site_name, observation_time, pm25
    FROM `{TABLE_ID}`
    WHERE observation_time >= '{START_TIME:%Y-%m-%d} 00:00:00'
    ORDER BY observation_time, site_id
    """
    return client.query(query).to_dataframe(create_bqstorage_client=False)


def prepare_forecast_data(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    features = create_pm25_features(raw)
    if isinstance(features["observation_time"].dtype, pd.DatetimeTZDtype):
        features["observation_time"] = features["observation_time"].dt.tz_localize(None)
    labelled = features.dropna(subset=[*FEATURE_COLUMNS, TARGET_COLUMN])
    return features, labelled


def main() -> None:
    raw = load_forecast_history()
    print(f"BigQuery 觀測資料 {len(raw):,} 筆")
    features, labelled = prepare_forecast_data(raw)
    run_backtest(labelled)
    print_latest_forecast(forecast_latest(features, labelled))


if __name__ == "__main__":
    main()
