# 12. README.md
cat << 'EOF' > README.md
# AI Help-Desk Agent (Qdrant Retriever Sprint)

Production-ready, modular monolith RAG system built with **FastAPI**, **LangGraph**, **Qdrant**, and **Sentence-Transformers**.

## Architecture & Guarantees
- **Two-Attempt Retrieval Loop:** Executes semantic search via `qdrant_search`. If similarity falls below threshold, LangGraph rewrites the query once and retries (hard-capped at 2 attempts).
- **Zero Hallucination Grounding:** `app/validator.py` cross-checks every cited `source` ID against retrieved Qdrant payloads or enforces `"none"`.
- **Production Scaling:** Switch `QDRANT_URL` from `:memory:` to `http://qdrant:6333` via `docker-compose up --build` for persistent distributed vector storage.

## Quickstart
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -v
uvicorn app.main:app --reload
