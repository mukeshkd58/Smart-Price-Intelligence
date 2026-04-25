# Optional: for deploying anywhere that takes a container (Fly.io, Railway,
# Cloud Run, your own VPS). Streamlit Cloud and Render's Python runtime do
# NOT need this — they build from requirements.txt directly.

FROM python:3.11-slim

# System-level deps. python:3.11-slim is small but missing a few things scipy
# and joblib like at runtime; install them upfront.
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
        build-essential libgomp1 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps first so docker layer cache survives source edits.
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir -r requirements.txt

# Then copy the rest.
COPY . .

# Streamlit's default port. Override with PORT env var for platforms like
# Render and Cloud Run.
ENV PORT=8501
EXPOSE 8501

# Use sh -c so $PORT expands at runtime.
CMD ["sh", "-c", "streamlit run app/streamlit_app.py \
        --server.port=${PORT} \
        --server.address=0.0.0.0 \
        --server.headless=true \
        --browser.gatherUsageStats=false"]
