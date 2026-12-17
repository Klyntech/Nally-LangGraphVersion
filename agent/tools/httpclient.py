"""Shared Creepy Crawley HTTP client with transient-error retries.

Flaw killed: a single connection reset (common while the Render service
wakes) was returned to the model as a tool error, and the model retried
the same call in a loop. Transport errors now retry with backoff here;
HTTP errors (4xx/5xx) are returned immediately as data.
"""

from __future__ import annotations

import os
import time
from typing import Any

import httpx

from config import get_settings

CREEPY_CRAWLEY_BASE_URL = "https://nallycreepycrawley.onrender.com"


def _headers() -> dict[str, str]:
    s = get_settings()
    h = {
        "Accept": "application/json",
        "Content-Type": "application/json",
        "User-Agent": "Nally-LangGraph/0.1",
    }
    key = getattr(s, "web_provider_api_key", "") or os.getenv("WEB_PROVIDER_API_KEY", "")
    if key:
        h["Authorization"] = f"Bearer {key}"
    return h


def creep_post(path: str, body: dict[str, Any], timeout: float = 180.0, retries: int = 1) -> dict[str, Any] | str:
    # retries=1: one retry absorbs a Render cold-start reset; more retries
    # just multiply latency when the service is actually down (measured).
    url = f"{CREEPY_CRAWLEY_BASE_URL.rstrip('/')}{path}"
    last_err = ""
    for attempt in range(retries + 1):
        try:
            with httpx.Client(timeout=timeout, follow_redirects=True) as client:
                r = client.post(url, headers=_headers(), json=body)
            if r.status_code == 401:
                return "Unauthorized — set WEB_PROVIDER_API_KEY correctly."
            if r.status_code >= 400:
                return f"HTTP {r.status_code} from {path}: {r.text[:1200]}"
            ctype = r.headers.get("content-type", "")
            if "application/json" in ctype:
                return r.json()
            return {"raw": r.text[:12000]}
        except (httpx.TransportError, httpx.TimeoutException) as e:
            last_err = f"Request failed ({path}): {e}"
            if attempt < retries:
                time.sleep(2 * (attempt + 1))
        except Exception as e:
            return f"Request failed ({path}): {e}"
    return last_err
