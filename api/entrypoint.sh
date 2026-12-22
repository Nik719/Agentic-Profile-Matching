#!/bin/sh
# Container entrypoint: build the vector store on first start, then run the API with one worker
# (sessions are in memory, so they must all live in one process).
set -eu

cd /app

count=$(python3 -c "from rag_engine.resume_rag import _get_collection; print(_get_collection().count())" | tail -n 1)

if [ "$count" = "0" ]; then
    if [ -z "${COHERE_API_KEY:-}" ]; then
        echo "error: the vector store (/app/chroma_db) is empty and COHERE_API_KEY is not set." >&2
        echo "error: set COHERE_API_KEY in .env so the resumes can be embedded on first start." >&2
        exit 1
    fi
    echo "entrypoint: vector store is empty; ingesting resumes/ (calls the Cohere embed API)"
    python3 -m rag_engine.resume_rag --ingest
else
    echo "entrypoint: vector store has $count items; skipping ingestion"
fi

exec uvicorn api.main:create_app --factory --host 0.0.0.0 --port 8000 --workers 1
