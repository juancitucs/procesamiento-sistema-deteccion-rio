"""Pruebas de integración de RiverWatch API (modo integrado y modo separado)."""

from __future__ import annotations

import io
from PIL import Image
from fastapi.testclient import TestClient

from main import create_app
from model import CLASSES


def _make_png_bytes(color: tuple[int, int, int] = (40, 110, 140)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (320, 240), color=color).save(buf, format="PNG")
    return buf.getvalue()


def test_integrated_mode_serves_frontend_and_api() -> None:
    app = create_app(serve_frontend="true")
    with TestClient(app) as client:
        res = client.get("/health")
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "ok"
        assert body["model_loaded"] is True
        assert body["frontend_served"] is True
        assert body["input_size"] == 224
        assert body["classes"] == [c["name"] for c in CLASSES]

        web = client.get("/")
        assert web.status_code == 200
        assert "RiverWatch" in web.text

        cfg = client.get("/config.js")
        assert cfg.status_code == 200
        assert "RIVERWATCH_API_URL" in cfg.text


def test_separated_api_only_mode() -> None:
    app = create_app(serve_frontend="false")
    with TestClient(app) as client:
        root = client.get("/", headers={"Origin": "http://127.0.0.1:5500"})
        assert root.status_code == 200
        assert root.headers.get("access-control-allow-origin") == "*"
        assert root.json()["frontend_served"] is False

        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["frontend_served"] is False


def test_classes_endpoint() -> None:
    app = create_app(serve_frontend="false")
    with TestClient(app) as client:
        res = client.get("/api/classes")
        assert res.status_code == 200
        data = res.json()
        assert data["num_classes"] == 4
        assert [c["key"] for c in data["classes"]] == [
            "limpio_organico",
            "residuo_no_plastico",
            "flotante_no_clasificado",
            "plastico_alto_riesgo",
        ]


def test_predict_valid_image() -> None:
    app = create_app(serve_frontend="false")
    with TestClient(app) as client:
        res = client.post(
            "/api/predict",
            files={"file": ("muestra.png", _make_png_bytes(), "image/png")},
            data={"location": "Río Osmore", "notes": "Prueba automatizada"},
        )
        assert res.status_code == 200
        body = res.json()
        expected_names = {c["name"] for c in CLASSES}
        assert body["class_name"] in expected_names
        assert 0.0 <= body["confidence"] <= 1.0
        assert set(body["probabilities"].keys()) == expected_names
        assert abs(sum(body["probabilities"].values()) - 1.0) < 1e-3
        assert body["location"] == "Río Osmore"
        assert body["notes"] == "Prueba automatizada"
        assert body["filename"] == "muestra.png"


def test_predict_large_image_auto_resizes() -> None:
    app = create_app(serve_frontend="false")
    buf = io.BytesIO()
    # Imagen 4K grande (3840x2160) que antes podía disparar 413 o alto consumo de memoria
    Image.new("RGB", (3840, 2160), color=(35, 95, 110)).save(buf, format="JPEG", quality=95)
    with TestClient(app) as client:
        res = client.post(
            "/api/predict",
            files={"file": ("foto_4k.jpg", buf.getvalue(), "image/jpeg")},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["class_name"] in {c["name"] for c in CLASSES}
        assert 0.0 <= body["confidence"] <= 1.0


def test_predict_rejects_invalid_file() -> None:
    app = create_app(serve_frontend="false")
    with TestClient(app) as client:
        res_bad_type = client.post(
            "/api/predict",
            files={"file": ("nota.txt", b"hola mundo", "text/plain")},
        )
        assert res_bad_type.status_code == 415

        res_corrupt = client.post(
            "/api/predict",
            files={"file": ("roto.jpg", b"not-a-real-jpeg", "image/jpeg")},
        )
        assert res_corrupt.status_code == 400
