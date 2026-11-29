from unittest.mock import patch

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from src.api import EXPECTED_FEATURES, model

client = TestClient(app)


@pytest.fixture
def record():
    return {
        "panel_area_m2": 20.0,
        "sunshine_hours": 6.0,
        "temp_c": 25.0,
        "dust_days": 2.0,
        "panel_age_yr": 1.0,
        "cloud_cover_pct": 20.0,
        "roof_type": "flat",
        "area": "Old City",
    }


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict(record):
    response = client.post("/predict", json=record)
    assert response.status_code == 200
    data = response.json()
    assert data["count"] == 1
    assert len(data["predictions"]) == 1
    expected = model.predict(pd.DataFrame([record])[EXPECTED_FEATURES])[0]
    assert data["predictions"][0] == pytest.approx(expected)


def test_prediction_changes_with_panel_area(record):
    first = client.post("/predict", json=record).json()["predictions"][0]
    second = client.post("/predict", json={**record, "panel_area_m2": 40.0}).json()["predictions"][
        0
    ]
    assert first != second


@pytest.mark.parametrize("field", EXPECTED_FEATURES)
def test_every_feature_is_required_before_inference(record, field):
    del record[field]
    with patch("src.api.model.predict") as predict:
        assert client.post("/predict", json=record).status_code == 422
    predict.assert_not_called()


@pytest.mark.parametrize(
    "updates",
    [
        {"panel_age_yr": 30.01},
        {"panel_age_yr": 31},
        {"dust_days": -1},
        {"temp_c": "not-a-number"},
        {"panel_age_yr": None},
        {"temp": 25},
        {"unexpected": 1},
        {"records": []},
    ],
)
def test_invalid_fields_never_reach_inference(record, updates):
    with patch("src.api.model.predict") as predict:
        assert client.post("/predict", json={**record, **updates}).status_code == 422
    predict.assert_not_called()


@pytest.mark.parametrize(
    "body",
    [{}, {"records": []}, {"records": [{"temp": 30.0}]}, {"records": [{"dust_days": -1}]}, []],
)
def test_default_and_batch_fallbacks_are_rejected(body):
    with patch("src.api.model.predict") as predict:
        assert client.post("/predict", json=body).status_code == 422
    predict.assert_not_called()


def test_client_boundaries_are_accepted(record):
    response = client.post("/predict", json={**record, "panel_age_yr": 30, "dust_days": 0})
    assert response.status_code == 200


def test_openapi_exposes_the_exact_assignment_contract():
    schema = app.openapi()["components"]["schemas"]["SolarRecord"]
    assert set(schema["required"]) == set(EXPECTED_FEATURES)
    assert set(schema["properties"]) == set(EXPECTED_FEATURES)
    assert schema["additionalProperties"] is False
    assert schema["properties"]["panel_age_yr"]["maximum"] == 30
    assert schema["properties"]["dust_days"]["minimum"] == 0
