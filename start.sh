#!/usr/bin/env bash
set -e

# 1. Start FastAPI evaluation API in the background (port 8000)
uvicorn ragvue.api:create_app --factory --host 0.0.0.0 --port 8000 &

# 2. Start Streamlit interactive UI in the foreground (port 7860 for Hugging Face Spaces)
exec streamlit run streamlit_app.py \
    --server.port=7860 \
    --server.address=0.0.0.0 \
    --server.headless=true \
    --server.enableCORS=false \
    --server.enableXsrfProtection=false
