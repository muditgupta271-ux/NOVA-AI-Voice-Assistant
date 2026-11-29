"""Comprehensive automated test suite for NOVA – AI Voice Assistant."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import app as nova_app


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Create a Flask test client backed by an isolated temporary SQLite database."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    db_file = str(tmp_path / "test_nova.db")
    flask_app = nova_app.create_app(db_path=db_file)
    flask_app.config["TESTING"] = True
    with flask_app.test_client() as test_client:
        yield test_client


def test_index_and_static_assets(client):
    res = client.get("/")
    assert res.status_code == 200
    html = res.get_data(as_text=True)
    for element_id in (
        "mic-btn",
        "waveform-canvas",
        "voice-select",
        "mute-btn",
        "stop-speak-btn",
        "clear-history-btn",
        "confirm-modal",
        "theme-toggle-btn",
        "header-status-badge",
    ):
        assert element_id in html

    assert client.get("/static/css/style.css").status_code == 200
    assert client.get("/static/js/script.js").status_code == 200


def test_health_never_exposes_keys(client, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("GEMINI_API_KEY", "secret-gemini-test")
    res = client.get("/api/health")
    assert res.status_code == 200
    payload = res.get_json()
    assert payload["status"] == "ok"
    assert payload["gemini_configured"] is True
    assert "weather_configured" not in payload
    raw = res.get_data(as_text=True)
    assert "secret-gemini-test" not in raw


def test_input_validation(client):
    assert client.post("/api/chat", data="not-json").status_code == 400
    assert client.post("/api/chat", json={"message": "   "}).status_code == 400
    assert client.post("/api/chat", json={"message": 123}).status_code == 400
    assert client.post("/api/chat", json={"message": "x" * 2001}).status_code == 400
    assert (
        client.post(
            "/api/chat", json={"message": "hello", "session_id": "../bad"}
        ).status_code
        == 400
    )


def test_builtin_tasks_time_date_intro_joke(client):
    time_res = client.post("/api/chat", json={"message": "What is the current time?"})
    assert time_res.status_code == 200
    assert "current time is" in time_res.get_json()["reply"].lower()

    date_res = client.post("/api/chat", json={"message": "What is today's date?"})
    assert date_res.status_code == 200
    assert "today's date is" in date_res.get_json()["reply"].lower()

    intro_res = client.post("/api/chat", json={"message": "Introduce yourself."})
    assert intro_res.status_code == 200
    assert "NOVA" in intro_res.get_json()["reply"]

    joke_res = client.post("/api/chat", json={"message": "Tell me a joke."})
    assert joke_res.status_code == 200
    assert len(joke_res.get_json()["reply"]) > 10


def test_external_site_commands_require_confirmation_action(client):
    cases = [
        ("Open Google.", "https://www.google.com", "Google"),
        ("Open YouTube.", "https://www.youtube.com", "YouTube"),
        ("Open Gmail.", "https://mail.google.com", "Gmail"),
    ]
    for prompt, expected_url, expected_label in cases:
        res = client.post("/api/chat", json={"message": prompt})
        assert res.status_code == 200
        data = res.get_json()
        assert data["action"]["type"] == "open_url"
        assert data["action"]["url"] == expected_url
        assert data["action"]["label"] == expected_label


def test_google_search_direct_and_followup(client):
    res = client.post("/api/chat", json={"message": "Search Flask tutorials on Google"})
    assert res.status_code == 200
    data = res.get_json()
    assert data["action"]["type"] == "open_url"
    assert data["action"]["url"] == "https://www.google.com/search?q=Flask+tutorials"

    ask_res = client.post("/api/chat", json={"message": "Search on Google"})
    assert ask_res.status_code == 200
    assert "what would you like me to search" in ask_res.get_json()["reply"].lower()

    follow_res = client.post("/api/chat", json={"message": "Python asyncio"})
    assert follow_res.status_code == 200
    assert (
        follow_res.get_json()["action"]["url"]
        == "https://www.google.com/search?q=Python+asyncio"
    )


def test_safe_math_calculator_and_code_injection_defense(client):
    assert "110" in client.post("/api/chat", json={"message": "Calculate 25 * 4 + 10"}).get_json()["reply"]
    assert "30" in client.post("/api/chat", json={"message": "What is 15 percent of 200?"}).get_json()["reply"]
    assert "12" in client.post("/api/chat", json={"message": "What is the square root of 144?"}).get_json()["reply"]
    assert "divide by zero" in client.post("/api/chat", json={"message": "Calculate 10 / 0"}).get_json()["reply"].lower()

    # Dangerous Python expressions must never be evaluated.
    assert nova_app.try_evaluate_math("Calculate __import__('os').system('echo pwned')") is None
    assert nova_app.try_evaluate_math("Calculate 2 ** 1000") is None



def test_gemini_missing_key_success_with_context_and_error(
    client, monkeypatch: pytest.MonkeyPatch
):
    # Missing API key returns graceful fallback
    no_key_res = client.post("/api/chat", json={"message": "Explain photosynthesis"})
    assert no_key_res.status_code == 200
    assert "gemini_api_key" in no_key_res.get_json()["reply"].lower()

    # Valid API key with mocked Gemini SDK passes conversational context
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-gemini-key")
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(
        text="Photosynthesis converts light energy into chemical energy."
    )

    with patch("app.genai.Client", return_value=mock_client):
        ok_res = client.post(
            "/api/chat", json={"message": "Can you summarize that simply?"}
        )
        assert ok_res.status_code == 200
        data = ok_res.get_json()
        assert data["intent"] == "gemini"
        assert "chemical energy" in data["reply"]

        call_kwargs = mock_client.models.generate_content.call_args.kwargs
        contents = call_kwargs["contents"]
        # Prior turn (user + assistant) + current user turn = 3 Content entries
        assert len(contents) == 3

    # Quota error handled gracefully
    mock_client_err = MagicMock()
    mock_client_err.models.generate_content.side_effect = RuntimeError("429 quota exceeded")
    with patch("app.genai.Client", return_value=mock_client_err):
        err_res = client.post("/api/chat", json={"message": "Tell me about Mars"})
        assert err_res.status_code == 200
        assert "quota" in err_res.get_json()["reply"].lower()


def test_sqlite_history_persistence_and_clear(client):
    client.post("/api/chat", json={"message": "What is the current time?"})
    client.post("/api/chat", json={"message": "Tell me a joke."})

    hist_res = client.get("/api/history")
    assert hist_res.status_code == 200
    messages = hist_res.get_json()["messages"]
    assert len(messages) == 4
    assert [m["role"] for m in messages] == ["user", "assistant", "user", "assistant"]

    del_res = client.delete("/api/history")
    assert del_res.status_code == 200
    assert del_res.get_json()["cleared"] is True
    assert del_res.get_json()["deleted_count"] == 4

    after_res = client.get("/api/history")
    assert after_res.get_json()["messages"] == []
