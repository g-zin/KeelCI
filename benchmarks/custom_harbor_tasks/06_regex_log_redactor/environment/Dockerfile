FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends tmux asciinema \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace
COPY mcp_sidecar.py /opt/mcp/mcp_sidecar.py
COPY workspace/ /workspace/
