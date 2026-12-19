"""
Shared HTTP layer for every API call (used by the OpenWeather and Open-Meteo clients).

Status-code handling
  200                       parse the JSON body
  401 / 403                 bad, missing or not-yet-activated key -> AuthError at once (retrying cannot help)
  429                       rate limited -> wait (Retry-After header if present) and retry
  5xx                       server problem -> retry with a growing delay
  other 4xx (e.g. 400, 404) our request is wrong -> ApiError at once with the server's reason
  timeouts / connection errors -> retry
After `max_retries` failed attempts an ApiError is raised. API keys are redacted from every message.
"""
import time

import requests

TIMEOUT = 30
MAX_RETRIES = 3


class ApiError(RuntimeError):
    """The API could not deliver data (after retries, or on a non-retryable error)."""


class AuthError(ApiError):
    """The API key is missing, wrong, or not active yet. Fix the key; do not retry or fall back silently."""


def _redact(text: str, secret: str) -> str:
    return text.replace(secret, "***") if secret else text


def _retry_after(resp: requests.Response, default: float) -> float:
    try:
        return min(float(resp.headers.get("Retry-After", default)), 60.0)
    except (TypeError, ValueError):
        return default


def get_json(url: str, params: dict, *, name: str, secret: str = "", auth_hint: str = "",
             max_retries: int = MAX_RETRIES) -> dict:
    """GET `url` and return the parsed JSON. `secret` (the API key) is hidden in all error text."""
    last_error = "unknown error"
    for attempt in range(1, max_retries + 1):
        wait = 2.0 * attempt
        try:
            resp = requests.get(url, params=params, timeout=TIMEOUT)
        except requests.RequestException as exc:                            # DNS, connection, timeout
            last_error = _redact(f"network error: {exc}", secret)
        else:
            code = resp.status_code
            print(f"[API] {name}: attempt {attempt} -> HTTP {code}")
            if code == 200:
                try:
                    return resp.json()
                except ValueError:
                    last_error = "response was not valid JSON"
            elif code in (401, 403):
                raise AuthError(f"{name} refused the API key (HTTP {code}). {auth_hint}".strip())
            elif code == 429:
                last_error = "429 Too Many Requests"
                wait = _retry_after(resp, 5.0 * attempt)
            elif code >= 500:
                last_error = f"{code} server error"
            else:
                try:
                    body = resp.json()
                    reason = body.get("reason") or body.get("message") or resp.text
                except (ValueError, AttributeError):
                    reason = resp.text
                raise ApiError(f"{name} rejected the request (HTTP {code}): {_redact(str(reason), secret)}")
        if attempt < max_retries:
            time.sleep(wait)
    raise ApiError(f"{name} failed after {max_retries} attempts: {last_error}")
