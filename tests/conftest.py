"""Shared fixtures."""

from __future__ import annotations

import importlib

import pytest


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("SAMPLES_PER_CLASS", "80")
    import app.config as config

    config.get_settings.cache_clear()
    return config.get_settings()


@pytest.fixture
def api_client(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "api-data"))
    monkeypatch.setenv("SAMPLES_PER_CLASS", "80")
    import app.config as config

    config.get_settings.cache_clear()
    from fastapi.testclient import TestClient

    main = importlib.import_module("app.main")
    with TestClient(main.app) as client:
        yield client
