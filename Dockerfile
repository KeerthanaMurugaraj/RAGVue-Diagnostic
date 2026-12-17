FROM python:3.11-slim

# Hugging Face Spaces requires running as non-root user (uid 1000)
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH="/home/user/.local/bin:${PATH}" \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Copy project metadata first for Docker layer caching
COPY --chown=user:user pyproject.toml README.md ./
COPY --chown=user:user ragvue ./ragvue
COPY --chown=user:user streamlit_app.py start.sh ./
COPY --chown=user:user assets ./assets
COPY --chown=user:user example_data ./example_data

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -e ".[all]" && \
    chmod +x /app/start.sh

# Hugging Face Spaces routes public traffic to port 7860
EXPOSE 7860

CMD ["/app/start.sh"]
