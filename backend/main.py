"""API FastAPI para RiverWatch (clasificación de residuos sólidos en ríos).

Soporta dos modos de despliegue:
- Separado (solo API): SERVE_FRONTEND=false (o cuando la carpeta ../frontend no existe).
- Integrado (API + Web en el mismo servidor): SERVE_FRONTEND=auto|true con ../frontend disponible.
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from model import CLASSES, INPUT_SIZE, InvalidImageError, RiverWasteClassifier

BACKEND_DIR = Path(__file__).resolve().parent
DEFAULT_FRONTEND_DIR = BACKEND_DIR.parent / "frontend"
# 0 = sin límite artificial (se reduce automáticamente en preprocess); por defecto 150 MB de seguridad
MAX_FILE_SIZE_MB = int(os.getenv("MAX_FILE_SIZE_MB", "150"))
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024 if MAX_FILE_SIZE_MB > 0 else 0
ALLOWED_CONTENT_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
    "application/octet-stream",
}


class PredictionResponse(BaseModel):
    class_id: int
    class_key: str
    class_name: str
    risk_level: str
    confidence: float
    probabilities: dict[str, float]
    inference_ms: float
    model: str
    filename: str
    location: str
    notes: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model: str
    input_size: int
    num_classes: int
    classes: list[str]
    frontend_served: bool


def _parse_origins(raw: str) -> list[str]:
    origins = [item.strip() for item in raw.split(",") if item.strip()]
    return origins or ["*"]


def _should_serve_frontend(mode: str, frontend_dir: Path) -> bool:
    normalized = mode.strip().lower()
    has_index = (frontend_dir / "index.html").is_file()
    if normalized in {"0", "false", "no", "off"}:
        return False
    if normalized in {"1", "true", "yes", "on"}:
        if not has_index:
            raise FileNotFoundError(
                f"SERVE_FRONTEND={mode}, pero no se encontró {frontend_dir / 'index.html'}."
            )
        return True
    return has_index


def create_app(
    serve_frontend: str | None = None,
    frontend_dir: Path | str | None = None,
    model_path: Path | str | None = None,
) -> FastAPI:
    mode = (
        serve_frontend
        if serve_frontend is not None
        else os.getenv("SERVE_FRONTEND", "auto")
    )
    resolved_frontend = Path(
        frontend_dir
        if frontend_dir is not None
        else os.getenv("FRONTEND_DIR", str(DEFAULT_FRONTEND_DIR))
    )
    resolved_model = model_path if model_path is not None else os.getenv("MODEL_PATH")
    mount_frontend = _should_serve_frontend(mode, resolved_frontend)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.classifier = RiverWasteClassifier(model_path=resolved_model)
        yield

    application = FastAPI(
        title="RiverWatch API",
        description=(
            "Servicio de clasificación de residuos sólidos en entornos fluviales "
            "usando MobileNetV3-Large (TorchScript)."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )
    application.state.frontend_served = mount_frontend

    origins = _parse_origins(os.getenv("ALLOWED_ORIGINS", "*"))
    application.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.get("/health", response_model=HealthResponse, tags=["Sistema"])
    async def health(request: Request) -> HealthResponse:
        """Verifica que el servidor esté activo y el modelo cargado."""
        classifier: RiverWasteClassifier | None = getattr(
            request.app.state, "classifier", None
        )
        return HealthResponse(
            status="ok" if classifier is not None else "degraded",
            model_loaded=classifier is not None,
            model="MobileNetV3-Large (TorchScript)",
            input_size=INPUT_SIZE,
            num_classes=len(CLASSES),
            classes=[c["name"] for c in CLASSES],
            frontend_served=mount_frontend,
        )

    @application.get("/api/classes", tags=["Modelo"])
    async def list_classes() -> dict[str, Any]:
        """Devuelve la taxonomía de las 4 clases configuradas en el modelo."""
        return {"num_classes": len(CLASSES), "classes": CLASSES}

    @application.post("/api/predict", response_model=PredictionResponse, tags=["Inferencia"])
    async def predict(
        request: Request,
        file: Annotated[UploadFile, File(description="Imagen JPG, JPEG, PNG o WEBP")],
        location: Annotated[str, Form()] = "",
        notes: Annotated[str, Form()] = "",
    ) -> PredictionResponse:
        """Recibe una imagen y devuelve la categoría predicha, confianza y probabilidades."""
        classifier: RiverWasteClassifier | None = getattr(
            request.app.state, "classifier", None
        )
        if classifier is None:
            raise HTTPException(status_code=503, detail="El modelo aún no está cargado.")

        content_type = (file.content_type or "").lower()
        if content_type and content_type not in ALLOWED_CONTENT_TYPES:
            raise HTTPException(
                status_code=415,
                detail=f"Formato no soportado ({content_type}). Usa JPG, PNG o WEBP.",
            )

        image_bytes = await file.read()
        if not image_bytes:
            raise HTTPException(status_code=400, detail="El archivo está vacío.")
        if MAX_FILE_SIZE_BYTES > 0 and len(image_bytes) > MAX_FILE_SIZE_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"La imagen supera el límite máximo de {MAX_FILE_SIZE_MB} MB.",
            )

        try:
            result = await run_in_threadpool(classifier.predict, image_bytes)
        except InvalidImageError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return PredictionResponse(
            **result,
            filename=file.filename or "imagen",
            location=location.strip(),
            notes=notes.strip(),
        )

    if mount_frontend:
        application.mount(
            "/",
            StaticFiles(directory=str(resolved_frontend), html=True),
            name="frontend",
        )
    else:
        @application.get("/", tags=["Sistema"])
        async def api_root() -> dict[str, Any]:
            """Información básica cuando la API se ejecuta separada del frontend."""
            return {
                "service": "RiverWatch API",
                "status": "ok",
                "frontend_served": False,
                "endpoints": {
                    "health": "/health",
                    "classes": "/api/classes",
                    "predict": "/api/predict",
                    "docs": "/docs",
                },
            }

    return application


app = create_app()


if __name__ == "__main__":
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("main:app", host=host, port=port, reload=True)
