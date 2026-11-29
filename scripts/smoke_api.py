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


def request_json(url: str, payload: dict | None = None):
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    request = Request(url, data=body, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=5) as response:
        return json.load(response)


def check_api(url: str) -> dict:
    url = url.rstrip("/")
    for attempt in range(30):
        try:
            if request_json(url + "/health").get("status") == "ok":
                break
        except (URLError, TimeoutError):
            pass
        if attempt == 29:
            raise RuntimeError("API did not become healthy")
        time.sleep(1)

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
