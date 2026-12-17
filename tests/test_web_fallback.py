"""Tavily fallback tests (Creepy Crawley transport failure -> Tavily)."""

import importlib
import sys

# agent.tools.__init__ re-exports the `web` tool over the submodule name,
# so fetch the module object explicitly.
webmod = importlib.import_module("agent.tools.web")
webmod = sys.modules["agent.tools.web"]
web = webmod.web


def test_search_falls_back_on_transport_failure(monkeypatch):
    monkeypatch.setattr(webmod, "creep_post", lambda path, body, timeout=180.0: "Request failed (/v1/search): [WinError 10054] Connection was reset")
    monkeypatch.setattr(webmod, "_tavily_search", lambda *a, **k: "TAVILY-SEARCH-OK")
    out = web.invoke({"mode": "search", "query": "anything", "max_results": 2})
    assert out == "TAVILY-SEARCH-OK"


def test_search_keeps_original_error_when_no_fallback(monkeypatch):
    monkeypatch.setattr(webmod, "creep_post", lambda path, body, timeout=180.0: "Request failed (/v1/search): down")
    monkeypatch.setattr(webmod, "_tavily_search", lambda *a, **k: None)
    out = web.invoke({"mode": "search", "query": "anything"})
    assert out.startswith("Request failed")


def test_search_no_fallback_on_auth_error(monkeypatch):
    # 401 is not transport failure: Tavily must NOT be substituted silently.
    monkeypatch.setattr(webmod, "creep_post", lambda path, body, timeout=180.0: "Unauthorized — set WEB_PROVIDER_API_KEY correctly.")
    monkeypatch.setattr(webmod, "_tavily_search", lambda *a, **k: "SHOULD-NOT-USE")
    out = web.invoke({"mode": "search", "query": "anything"})
    assert "Unauthorized" in out


def test_scrape_falls_back_on_transport_failure(monkeypatch):
    monkeypatch.setattr(webmod, "creep_post", lambda path, body, timeout=180.0: "Request failed (/v1/scrape): down")
    monkeypatch.setattr(webmod, "_tavily_scrape", lambda url: "TAVILY-SCRAPE-OK")
    out = web.invoke({"mode": "scrape", "url": "https://example.com"})
    assert out == "TAVILY-SCRAPE-OK"


def test_is_transport_failure_classification():
    assert webmod._is_transport_failure("Request failed (/v1/search): x")
    assert webmod._is_transport_failure("HTTP 503 from /v1/search: x")
    assert not webmod._is_transport_failure("Unauthorized — set WEB_PROVIDER_API_KEY correctly.")
    assert not webmod._is_transport_failure({"results": []})
    assert not webmod._is_transport_failure("HTTP 404 from /v1/search: x")
