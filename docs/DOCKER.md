# Running with Docker

This project ships as two containers — the **API** (FastAPI) and the **client**
(Streamlit) — wired together with Docker Compose. This guide explains the
concepts and the exact commands.

## Concepts in 60 seconds

| Term | What it is |
|------|-----------|
| **Image** | A frozen snapshot: base OS + your code + installed dependencies. A blueprint. |
| **Container** | A running instance of an image (the actual process). |
| **Dockerfile** | The recipe that builds an image (`FROM`, `COPY`, `RUN`, `CMD`). |
| **docker-compose.yml** | Describes several containers + how they connect, so one command runs everything. |
| **Volume** | Storage that lives *outside* the container, so data (the SQLite DB) survives restarts. |
| **Network** | A private network Compose creates; containers reach each other by **service name** (the client calls `http://api:8000`). |

## Prerequisites
- **Docker Desktop** installed and running (Mac/Windows) or Docker Engine (Linux).
- **Ollama running on your host** (`ollama serve`) with the models pulled
  (`ollama pull llama3.2 && ollama pull nomic-embed-text`). The API container
  reaches it via `host.docker.internal`.

## Run it

```bash
# from the project root
docker compose up --build
```

That builds both images (first time is slow — it installs everything) and
starts both containers. Then open:

- Client UI  → http://localhost:8501
- API docs   → http://localhost:8000/docs

Stop with `Ctrl+C`, or run detached and stop later:

```bash
docker compose up --build -d      # run in the background
docker compose logs -f            # watch logs
docker compose down               # stop & remove containers (keeps the volume)
docker compose down -v            # also delete the data volume (fresh start)
```

## How the pieces fit (this project)

- `backend/Dockerfile` builds the API image: installs `requirements.txt` +
  `backend/requirements-api.txt`, copies `modules/` (the shared core) and
  `backend/`, and runs `uvicorn`.
- `frontend/Dockerfile` builds the client image: installs `requirements.txt`,
  copies `modules/` + `frontend/`, and runs `streamlit`.
- `docker-compose.yml`:
  - maps ports `8000` (API) and `8501` (client) to your host,
  - sets `API_BASE=http://api:8000` so the client finds the API by service name,
  - sets `OLLAMA_BASE=http://host.docker.internal:11434` so the API finds Ollama
    on your host,
  - mounts a named volume `fc_data` at `/data` so the SQLite database persists.

## Common issues

- **Client can't reach the API** → the client uses `http://api:8000` *inside*
  Docker, not `localhost`. That's already set via `API_BASE`.
- **Chatbot/insights error** → Ollama isn't reachable. Make sure `ollama serve`
  is running on the host and the models are pulled. On Linux, `host.docker.internal`
  is provided by the `extra_hosts` line in the compose file.
- **Port already in use** → something else is on 8000/8501. Change the left side
  of the `ports:` mapping (e.g. `"8600:8000"`).
- **Want a clean database** → `docker compose down -v` removes the volume.

## Note
Ollama itself is **not** containerised here — it runs natively on your machine
(that's where the models and GPU/Metal acceleration live). The containers simply
call out to it. This keeps the images small and inference fast.
