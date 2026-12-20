# Task 4 — Secured FastAPI Backend

This folder contains the FastAPI application, settings, LLM integration, memory and tool modules, plus the pytest suite. The API includes API-key authentication, public health check, session routes, Pydantic validation, dependency injection, CORS configuration and consistent HTTP error responses.

Run from the complete project root after installing `requirements.txt` and configuring `.env`:

```bash
uvicorn app.main:app --reload
pytest -q
```
