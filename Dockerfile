# syntax=docker/dockerfile:1.7
# CareLoop: multi-stage, non-root image. Decision support only; not a medical device.

ARG PYTHON_VERSION=3.11

# --------------------------------------------------------------------------- builder
FROM python:${PYTHON_VERSION}-slim AS builder

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

WORKDIR /build

# Layer 1: third-party dependencies only. This layer is rebuilt only when pyproject.toml changes,
# so editing source files does not re-download langgraph, scikit-learn, etc.
COPY pyproject.toml ./
RUN python -c "import tomllib; print('\n'.join(tomllib.load(open('pyproject.toml', 'rb'))['project']['dependencies']))" \
        > /tmp/requirements.txt \
    && pip install -r /tmp/requirements.txt

# Layer 2: the package itself (wheel build; dependencies are already satisfied).
COPY README.md LICENSE ./
COPY src ./src
RUN pip install --no-deps .

# --------------------------------------------------------------------------- runtime
FROM python:${PYTHON_VERSION}-slim AS runtime

ARG VERSION=0.1.0
LABEL org.opencontainers.image.title="careloop" \
      org.opencontainers.image.description="Persistent, clinician-in-the-loop healthcare AI agents (decision support; not a medical device)" \
      org.opencontainers.image.source="https://github.com/krishnakm143/careloop" \
      org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.version="${VERSION}"

ENV PATH="/opt/venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONFAULTHANDLER=1 \
    CARELOOP_ENV=dev \
    CARELOOP_SKILLS_DIR=/app/skills \
    CARELOOP_SYNTHEA_DIR=/app/data/synthea \
    CARELOOP_KNOWLEDGE_DIR=/app/data/knowledge \
    CARELOOP_HTTP_CACHE_DIR=/var/cache/careloop/http \
    CARELOOP_FHIR_OVERLAY_DIR=/var/lib/careloop/overlay \
    CARELOOP_PORT=8000

# Fixed uid/gid so bind mounts and named volumes have predictable ownership.
RUN groupadd --system --gid 10001 careloop \
    && useradd --system --uid 10001 --gid careloop --home-dir /home/careloop --create-home --shell /usr/sbin/nologin careloop \
    && mkdir -p /app /var/cache/careloop/http /var/lib/careloop/overlay \
    && chown -R careloop:careloop /app /var/cache/careloop /var/lib/careloop

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app
COPY --chown=careloop:careloop skills ./skills
COPY --chown=careloop:careloop data ./data
COPY --chown=careloop:careloop scripts/entrypoint.sh scripts/wait_for_db.py ./scripts/
RUN chmod 0755 /app/scripts/entrypoint.sh

USER 10001:10001
VOLUME ["/var/cache/careloop", "/var/lib/careloop"]
EXPOSE 8000

# /health answers 200 as soon as the app is up (status "starting" until the runtime is built).
HEALTHCHECK --interval=15s --timeout=5s --start-period=40s --retries=5 \
    CMD ["python", "-c", "import os, sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:%s/health' % os.environ.get('CARELOOP_PORT', '8000'), timeout=4).status == 200 else 1)"]

ENTRYPOINT ["/app/scripts/entrypoint.sh"]
CMD ["careloop", "serve", "--host", "0.0.0.0"]
