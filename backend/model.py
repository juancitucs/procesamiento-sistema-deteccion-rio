"""Carga e inferencia del modelo MobileNetV3-Large (TorchScript) para RiverWatch."""

from __future__ import annotations

import io
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from torch.jit import _serialization as _jit_serialization

# Permite imágenes de cámaras de alta resolución (4K/8K/RAW-PNG) sin error de DecompressionBomb
Image.MAX_IMAGE_PIXELS = 250_000_000

MODEL_FILENAME = "mobilenet_v3_large_basura_rio_torchscript.pt"
INPUT_SIZE = 224
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

CLASSES: list[dict[str, Any]] = [
    {
        "id": 0,
        "key": "limpio_organico",
        "name": "Limpio / orgánico",
        "risk_level": "Nulo",
        "description": "Superficie de agua limpia o materia orgánica natural (ramas, hojas, pasto).",
    },
    {
        "id": 1,
        "key": "residuo_no_plastico",
        "name": "Residuo no plástico",
        "risk_level": "Moderado",
        "description": "Residuos antropogénicos no plásticos o compuestos (cartón, multicapa, caucho, etc.).",
    },
    {
        "id": 2,
        "key": "flotante_no_clasificado",
        "name": "Flotante no clasificado",
        "risk_level": "Alto",
        "description": "Residuo flotante confirmado cuyo subtipo de material no está diferenciado.",
    },
    {
        "id": 3,
        "key": "plastico_alto_riesgo",
        "name": "Plástico de alto riesgo",
        "risk_level": "Muy alto",
        "description": "Macroplásticos flotantes (botellas, bolsas y basura plástica) de prioridad crítica.",
    },
]


class InvalidImageError(ValueError):
    """Se lanza cuando los bytes enviados no corresponden a una imagen válida."""


def _load_torchscript(path: Path) -> torch.nn.Module:
    """Carga un archivo TorchScript compatible con PyTorch 2.4–2.16+."""
    jit_load = getattr(torch.jit, "load", _jit_serialization.load)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning)
        model = jit_load(str(path), map_location="cpu")
    model.eval()
    return model


class RiverWasteClassifier:
    """Envoltorio de inferencia CPU para el modelo MobileNetV3-Large TorchScript."""

    def __init__(self, model_path: Path | str | None = None) -> None:
        self.model_path = (
            Path(model_path)
            if model_path is not None
            else Path(__file__).resolve().parent / MODEL_FILENAME
        )
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"No se encontró el archivo del modelo en: {self.model_path}"
            )

        self.device = torch.device("cpu")
        self.model = _load_torchscript(self.model_path)
        self._warmup()

    def _warmup(self) -> None:
        """Ejecuta una pasada inicial para estabilizar la latencia de la primera petición."""
        dummy = torch.zeros((1, 3, INPUT_SIZE, INPUT_SIZE), dtype=torch.float32)
        with torch.inference_mode():
            out = self.model(dummy)
        if out.ndim != 2 or out.shape[1] != len(CLASSES):
            raise RuntimeError(
                f"Salida inesperada del modelo: {tuple(out.shape)}; se esperaba (1, {len(CLASSES)})."
            )

    @staticmethod
    def preprocess(image_bytes: bytes) -> torch.Tensor:
        """Aplica el mismo preprocesamiento que en validación/test (RGB 224x224 + ImageNet).

        Si la imagen es muy grande (4K/8K), la reduce progresivamente de forma eficiente en memoria.
        """
        try:
            with Image.open(io.BytesIO(image_bytes)) as raw_img:
                # Decodificación acelerada para JPEGs muy grandes antes de redimensionar
                if raw_img.format == "JPEG" and max(raw_img.size) > INPUT_SIZE * 4:
                    raw_img.draft("RGB", (INPUT_SIZE * 2, INPUT_SIZE * 2))
                img = ImageOps.exif_transpose(raw_img).convert("RGB")
                if max(img.size) > INPUT_SIZE * 4:
                    img.thumbnail((INPUT_SIZE * 2, INPUT_SIZE * 2), Image.Resampling.BILINEAR)
                if img.size != (INPUT_SIZE, INPUT_SIZE):
                    downscaling = img.width > INPUT_SIZE or img.height > INPUT_SIZE
                    resample = (
                        Image.Resampling.BOX if downscaling else Image.Resampling.BILINEAR
                    )
                    img = img.resize((INPUT_SIZE, INPUT_SIZE), resample)
                rgb = np.asarray(img, dtype=np.float32) / 255.0
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise InvalidImageError("El archivo enviado no es una imagen válida.") from exc

        normalized = (rgb - IMAGENET_MEAN) / IMAGENET_STD
        chw = np.ascontiguousarray(normalized.transpose(2, 0, 1))
        return torch.from_numpy(chw).unsqueeze(0)

    def predict(self, image_bytes: bytes) -> dict[str, Any]:
        """Clasifica una imagen y devuelve la categoría predicha, confianza y probabilidades."""
        tensor = self.preprocess(image_bytes).to(self.device)
        t0 = time.perf_counter()
        with torch.inference_mode():
            logits = self.model(tensor)
            probs = torch.softmax(logits.float(), dim=1)[0].cpu().numpy()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        pred_idx = int(np.argmax(probs))
        pred_meta = CLASSES[pred_idx]
        probabilities = {
            cls["name"]: round(float(probs[cls["id"]]), 6) for cls in CLASSES
        }

        return {
            "class_id": pred_meta["id"],
            "class_key": pred_meta["key"],
            "class_name": pred_meta["name"],
            "risk_level": pred_meta["risk_level"],
            "confidence": round(float(probs[pred_idx]), 6),
            "probabilities": probabilities,
            "inference_ms": round(elapsed_ms, 2),
            "model": "MobileNetV3-Large (TorchScript)",
        }
