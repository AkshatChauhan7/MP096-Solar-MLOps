"""Readiness must tolerate startup resets without masking application failures."""

import io
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError, URLError

import pytest

from scripts.smoke_api import request_json, wait_for_health


def json_response(body=b'{"status":"ok"}'):
    response = MagicMock()
    response.__enter__.return_value = io.BytesIO(body)
    return response


@pytest.mark.parametrize(
    "failure",
    [
        ConnectionResetError("startup reset"),
        ConnectionRefusedError("not listening"),
        URLError("not ready"),
        TimeoutError("slow"),
    ],
)
def test_readiness_recovers_after_transient_startup_failure(failure):
    with (
        patch("scripts.smoke_api.urlopen", side_effect=[failure, json_response()]) as opened,
        patch("scripts.smoke_api.time.sleep"),
    ):
        wait_for_health("http://localhost:18000")
    assert opened.call_count == 2
    assert opened.call_args.args[0].full_url == "http://localhost:18000/health"
    assert opened.call_args.kwargs["timeout"] <= 2


def test_readiness_deadline_is_bounded_and_reports_last_error():
    clock = [0.0]
    with (
        patch("scripts.smoke_api.time.monotonic", side_effect=lambda: clock[0]),
        patch(
            "scripts.smoke_api.time.sleep",
            side_effect=lambda seconds: clock.__setitem__(0, clock[0] + seconds),
        ),
        patch(
            "scripts.smoke_api.urlopen", side_effect=ConnectionResetError("still starting")
        ) as opened,
    ):
        with pytest.raises(TimeoutError, match="within 3s.*still starting"):
            wait_for_health("http://localhost:18000", timeout=3)
    assert clock[0] == 3
    assert opened.call_count == 3


@pytest.mark.parametrize("status", [400, 404, 500])
def test_readiness_does_not_hide_application_or_endpoint_errors(status):
    error = HTTPError("http://localhost/health", status, "failure", {}, None)
    with patch("scripts.smoke_api.urlopen", side_effect=error) as opened:
        with pytest.raises(HTTPError) as caught:
            wait_for_health("http://localhost")
    assert caught.value.code == status
    opened.assert_called_once()


def test_readiness_retries_temporary_service_unavailable():
    error = HTTPError("http://localhost/health", 503, "starting", {}, None)
    with (
        patch("scripts.smoke_api.urlopen", side_effect=[error, json_response()]),
        patch("scripts.smoke_api.time.sleep"),
    ):
        wait_for_health("http://localhost")


def test_readiness_waits_for_status_ok_and_rejects_malformed_json():
    with (
        patch(
            "scripts.smoke_api.urlopen",
            side_effect=[json_response(b'{"status":"starting"}'), json_response()],
        ),
        patch("scripts.smoke_api.time.sleep"),
    ):
        wait_for_health("http://localhost")
    with patch("scripts.smoke_api.urlopen", return_value=json_response(b"not-json")) as opened:
        with pytest.raises(ValueError):
            wait_for_health("http://localhost")
    opened.assert_called_once()


def test_prediction_transport_reset_retries_the_same_body():
    with (
        patch(
            "scripts.smoke_api.urlopen",
            side_effect=[ConnectionResetError(), json_response(b'{"predictions":[12.5]}')],
        ) as opened,
        patch("scripts.smoke_api.time.sleep"),
    ):
        assert request_json("http://localhost/predict", {"a": 1}) == {"predictions": [12.5]}
    assert opened.call_args_list[0].args[0].data == opened.call_args_list[1].args[0].data


def test_prediction_retries_are_bounded():
    with (
        patch("scripts.smoke_api.urlopen", side_effect=ConnectionResetError()) as opened,
        patch("scripts.smoke_api.time.sleep"),
    ):
        with pytest.raises(ConnectionResetError):
            request_json("http://localhost/predict", {"a": 1})
    assert opened.call_count == 3


@pytest.mark.parametrize("status", [422, 500])
def test_prediction_validation_and_server_errors_are_not_retried(status):
    error = HTTPError("http://localhost/predict", status, "failure", {}, None)
    with patch("scripts.smoke_api.urlopen", side_effect=error) as opened:
        with pytest.raises(HTTPError):
            request_json("http://localhost/predict", {"a": 1})
    opened.assert_called_once()
