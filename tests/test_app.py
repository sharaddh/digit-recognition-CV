import pytest


def test_index_returns_tailwind_ui():
    pytest.importorskip("fastapi")
    pytest.importorskip("tensorflow")
    from fastapi.testclient import TestClient

    from app import app

    response = TestClient(app).get("/")

    assert response.status_code == 200
    assert "Handwritten Digit Recognition" in response.text
    assert "cdn.tailwindcss.com" in response.text
