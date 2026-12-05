import os

import requests
from dotenv import load_dotenv
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


load_dotenv()


def create_retry_session() -> requests.Session:
    """建立具有自動重試功能的 HTTP Session。"""

    retry_strategy = Retry(
        total=3,
        connect=3,
        read=3,
        backoff_factor=2,
        status_forcelist=[
            429,
            500,
            502,
            503,
            504,
        ],
        allowed_methods=["GET"],
    )

    adapter = HTTPAdapter(
        max_retries=retry_strategy
    )

    session = requests.Session()
    session.mount("https://", adapter)
    session.mount("http://", adapter)

    return session


def fetch_aqi_data() -> list[dict]:
    """取得環境部 AQI 即時資料。"""

    api_key = os.getenv("MOENV_API_KEY")

    if not api_key:
        raise ValueError(
            "找不到 MOENV_API_KEY，請檢查 .env。"
        )

    url = (
        "https://data.moenv.gov.tw/"
        "api/v2/aqx_p_432"
    )

    params = {
        "format": "json",
        "offset": 0,
        "limit": 1000,
        "api_key": api_key,
    }

    session = create_retry_session()

    response = session.get(
        url,
        params=params,
        timeout=(10, 60),
    )

    response.raise_for_status()

    data = response.json()

    if isinstance(data, list):
        records = data
    else:
        records = data.get("records", [])

    if not records:
        raise ValueError(
            "環境部 API 回傳成功，但沒有 AQI 資料。"
        )

    return records


def fetch_weather_data() -> list[dict]:
    """取得中央氣象署逐時氣象資料。"""

    api_key = os.getenv("CWA_API_KEY")

    if not api_key:
        raise ValueError(
            "找不到 CWA_API_KEY，請檢查 .env。"
        )

    url = (
        "https://opendata.cwa.gov.tw/"
        "api/v1/rest/datastore/"
        "O-A0001-001"
    )

    params = {
        "Authorization": api_key,
        "format": "JSON",
    }

    session = create_retry_session()

    response = session.get(
        url,
        params=params,
        timeout=(10, 120),
    )

    response.raise_for_status()

    data = response.json()

    stations = (
        data.get("records", {})
        .get("Station", [])
    )

    if not stations:
        raise ValueError(
            "氣象署 API 回傳成功，但沒有 Station 資料。"
        )

    return stations