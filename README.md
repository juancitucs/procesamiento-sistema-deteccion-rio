# RiverWatch — Frontend + Backend separados (con soporte integrado)

Estructura desacoplada en dos carpetas independientes:

```text
WEB/
├── frontend/                  # Web estática (HTML/JS), desplegable por separado
│   ├── index.html
│   └── config.js              # URL por defecto de la API para deploy separado
└── backend/                   # API FastAPI + uv + modelo TorchScript
    ├── pyproject.toml
    ├── .python-version
    ├── main.py
    ├── model.py
    ├── test_api.py
    └── mobilenet_v3_large_basura_rio_torchscript.pt
```

---

## Opción 1: Hostear ambos al mismo tiempo (1 solo servidor)

Por defecto (`SERVE_FRONTEND=auto`), si `../frontend/index.html` existe, FastAPI sirve tanto la API como la web en el mismo puerto:

```bash
cd WEB/backend
uv sync
uv run uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

- **Web:** http://127.0.0.1:8000/
- **Docs Swagger:** http://127.0.0.1:8000/docs
- **Health:** http://127.0.0.1:8000/health

---

## Opción 2: Hostear por separado en local (2 procesos / 2 puertos)

### Terminal 1 — Solo Backend (API en `:8000`)

```bash
cd WEB/backend
uv sync
SERVE_FRONTEND=false uv run uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

### Terminal 2 — Solo Frontend (estático en `:5500`)

```bash
cd WEB/frontend
python3 -m http.server 5500
```

Abre http://127.0.0.1:5500/. El frontend detectará automáticamente la API en `http://127.0.0.1:8000` (o puedes cambiar la URL desde **Conexión API** o pasando `?api=http://127.0.0.1:8000`).

---

## Opción 3: Desplegar por separado en producción

- **Backend (`WEB/backend/`):** despliega solo esa carpeta en Render, Railway, Fly.io o un VPS con:
  ```bash
  SERVE_FRONTEND=false ALLOWED_ORIGINS=https://tu-frontend.vercel.app uv run uvicorn main:app --host 0.0.0.0 --port 8000
  ```
- **Frontend (`WEB/frontend/`):** sube solo esa carpeta a Vercel, Netlify, Cloudflare Pages o GitHub Pages y configura la URL del backend en `frontend/config.js`:
  ```js
  window.RIVERWATCH_API_URL = "https://tu-backend.onrender.com";
  ```

---

## Endpoints de la API

| Método | Ruta | Descripción |
|---|---|---|
| `GET` | `/health` | Estado del servidor, modelo cargado y si sirve frontend. |
| `GET` | `/api/classes` | Lista de las 4 clases (`0..3`) y su nivel de riesgo. |
| `POST` | `/api/predict` | `multipart/form-data` con `file`, `location` y `notes`. |

## Pruebas

```bash
cd WEB/backend
uv run pytest -v
```
