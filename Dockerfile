FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DESK_ROBOT_CACHE=/cache/desk-robot \
    HF_HOME=/cache/huggingface

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        espeak-ng \
        libegl1 \
        libgl1 \
        libgles2 \
        libglib2.0-0 \
        libgomp1 \
        libportaudio2 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app/server

COPY server/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY server/ ./
RUN cp -a /app/server/models /opt/bundled-models \
    && mkdir -p /cache/desk-robot /cache/huggingface /app/server/faces/custom /app/server/characters /app/server/debug

EXPOSE 8765 8766

# Seed bundled YuNet model if /app/server/models is mounted to an empty persistent volume
CMD ["sh", "-c", "cp -n /opt/bundled-models/* /app/server/models/ 2>/dev/null || true; exec python -u launcher.py"]
