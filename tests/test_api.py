"""API-layer tests with a fake `requests.get` (no internet, no real key)."""
import pandas as pd
import pytest
import requests

import config
from etl import http_client, openweather_client


class FakeResponse:
    def __init__(self, code, body=None, headers=None):
        self.status_code, self._body, self.headers, self.text = code, body or {}, headers or {}, str(body)

    def json(self):
        return self._body


def fake_get(*responses):
    it = iter(responses)

    def get(url, params=None, timeout=None):
        r = next(it)
        if isinstance(r, Exception):
            raise r
        return r
    return get


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(http_client.time, "sleep", lambda s: None)


def call():
    return http_client.get_json("https://example.org/api", {}, name="Test API", secret="SECRETKEY")


def test_retries_429_and_5xx_then_succeeds(monkeypatch):
    monkeypatch.setattr(requests, "get", fake_get(FakeResponse(429, headers={"Retry-After": "1"}),
                                                  FakeResponse(500), FakeResponse(200, {"ok": 1})))
    assert call() == {"ok": 1}


def test_400_is_not_retried_and_shows_reason(monkeypatch):
    monkeypatch.setattr(requests, "get", fake_get(FakeResponse(400, {"reason": "bad latitude"})))
    with pytest.raises(http_client.ApiError, match="bad latitude"):
        call()


def test_401_raises_auth_error_with_hint(monkeypatch):
    monkeypatch.setattr(requests, "get", fake_get(FakeResponse(401, {"message": "Invalid API key"})))
    with pytest.raises(http_client.AuthError, match="HTTP 401"):
        http_client.get_json("https://example.org", {}, name="OpenWeather", secret="SECRETKEY", auth_hint="Check .env")


def test_gives_up_after_three_429(monkeypatch):
    monkeypatch.setattr(requests, "get", fake_get(*[FakeResponse(429)] * 3))
    with pytest.raises(http_client.ApiError, match="3 attempts"):
        call()


def test_key_is_redacted_from_network_errors(monkeypatch):
    err = requests.ConnectionError("failed: https://x/?appid=SECRETKEY")
    monkeypatch.setattr(requests, "get", fake_get(err, err, err))
    with pytest.raises(http_client.ApiError) as exc:
        call()
    assert "SECRETKEY" not in str(exc.value) and "***" in str(exc.value)


def test_openweather_parsing_renames_and_converts_to_local_time(monkeypatch):
    monkeypatch.setattr(config.settings, "openweather_api_key", config.SecretStr("KEY"))
    payload = {"list": [{"dt": 1606478400, "main": {"aqi": 2},
                         "components": {"co": 270.4, "no": 5.9, "no2": 43.2, "o3": 4.8, "so2": 14.5,
                                        "pm2_5": 13.4, "pm10": 15.5, "nh3": 0.3}}]}
    monkeypatch.setattr(openweather_client, "get_json", lambda *a, **k: payload)
    df = openweather_client.fetch_air(31.5, 74.3, past_days=1)
    assert {"pm2_5", "carbon_monoxide", "nitrogen_dioxide", "ozone", "nitrogen_monoxide", "ammonia"} <= set(df.columns)
    # 1606478400 = 2020-11-27 12:00 UTC = 17:00 in Pakistan (UTC+5)
    assert df["timestamp"].iloc[0] == pd.Timestamp("2020-11-27 17:00")


def test_openweather_without_key_raises_auth_error(monkeypatch):
    monkeypatch.setattr(config.settings, "openweather_api_key", config.SecretStr(""))
    with pytest.raises(http_client.AuthError, match="OPENWEATHER_API_KEY"):
        openweather_client.fetch_air(31.5, 74.3, past_days=1)


def test_settings_read_key_from_environment_and_hide_it(monkeypatch):
    monkeypatch.setenv("OPENWEATHER_API_KEY", "abc123")
    s = config.Settings()
    assert s.openweather_api_key.get_secret_value() == "abc123"
    assert "abc123" not in repr(s)


def test_provider_resolution(monkeypatch):
    monkeypatch.setattr(config.settings, "openweather_api_key", config.SecretStr("K"))
    assert config.resolve_air_provider() == "openweather"
    monkeypatch.setattr(config.settings, "openweather_api_key", config.SecretStr(""))
    assert config.resolve_air_provider() == "open-meteo"
    assert config.resolve_air_provider("openweather") == "openweather"
