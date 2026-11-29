"""Verify a running API against all committed champion holdout predictions."""

import argparse
import json
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FEATURES = [
    "panel_area_m2",
    "sunshine_hours",
    "temp_c",
    "dust_days",
    "panel_age_yr",
    "cloud_cover_pct",
    "roof_type",
    "area",
]


def request_json(
    url: str,
    payload: dict | None = None,
    *,
    timeout: float = 5,
    attempts: int = 3,
    retry_delay: float = 0.5,
):
    """Retry transport failures only; HTTP errors and bad JSON remain failures.

    Prediction requests are stateless, so repeating a request after a dropped
    connection cannot change the model or registry. Validation errors must
    propagate immediately so the smoke test can verify their exact status.
    """
    if attempts < 1:
        raise ValueError("attempts must be positive")
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    request = Request(url, data=body, headers={"Content-Type": "application/json"})
    for attempt in range(attempts):
        try:
            with urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except HTTPError:
            raise
        except (URLError, ConnectionError, TimeoutError):
            if attempt == attempts - 1:
                raise
            time.sleep(retry_delay)


def wait_for_health(url: str, *, timeout: float = 60, interval: float = 1) -> None:
    """Require a successful health response before the monotonic deadline.

    Docker can publish a port before Uvicorn finishes importing dependencies
    and loading the model. Connections may reset during this interval without
    being wrapped in URLError. Never retry HTTP 4xx/500 or malformed responses.
    """
    if timeout <= 0 or interval <= 0:
        raise ValueError("Readiness timeout and interval must be positive")
    deadline = time.monotonic() + timeout
    last_error = None
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(
                f"API did not become healthy within {timeout}s: {last_error}"
            ) from last_error
        try:
            health = request_json(url + "/health", timeout=min(2, remaining), attempts=1)
            if health.get("status") == "ok":
                return
            last_error = RuntimeError(f"Unexpected health response: {health!r}")
        except HTTPError as error:
            if error.code not in (502, 503, 504):
                raise
            last_error = error
        except (URLError, ConnectionError, TimeoutError) as error:
            last_error = error
        time.sleep(min(interval, max(0, deadline - time.monotonic())))


def check_api(url: str) -> dict:
    url = url.rstrip("/")
    print(f"Waiting up to 60s for {url}/health", flush=True)
    wait_for_health(url)
    print("API is healthy; checking predictions and validation", flush=True)

    holdout = pd.read_csv(ROOT / "data/raw/holdout_features.csv")
    expected = pd.read_csv(ROOT / "predictions/holdout_predictions.csv")
    if (
        list(expected.columns) != ["record_id", "prediction"]
        or holdout["record_id"].tolist() != expected["record_id"].tolist()
    ):
        raise ValueError("Holdout predictions must preserve the original IDs and order")
    records = holdout[FEATURES].to_dict(orient="records")
    predictions = []
    for record in records:
        result = request_json(url + "/predict", record)
        if result["count"] != 1 or len(result["predictions"]) != 1:
            raise ValueError("Each request must return exactly one prediction")
        predictions.append(result["predictions"][0])
    np.testing.assert_allclose(predictions, expected["prediction"], rtol=1e-10, atol=1e-10)

    invalid = [
        {**records[0], "panel_age_yr": 31},
        {**records[0], "dust_days": -1},
        {},
        {"records": records[:1]},
        {"records": [{**records[0], "dust_days": -1}]},
    ]
    for record in invalid:
        try:
            request_json(url + "/predict", record)
        except HTTPError as error:
            if error.code != 422:
                raise
        else:
            raise AssertionError("Invalid request reached inference instead of returning 422")
    return {
        "health": "ok",
        "predictions_matched": len(predictions),
        "invalid_requests_rejected": len(invalid),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    print(json.dumps(check_api(args.url)))


if __name__ == "__main__":
    main()
