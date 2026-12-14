from config import get_env


def test_strips_inline_comment(monkeypatch):
    monkeypatch.setenv("X", "value  # trailing comment")
    assert get_env("X") == "value"


def test_default_when_unset(monkeypatch):
    monkeypatch.delenv("X", raising=False)
    assert get_env("X", "d") == "d"
