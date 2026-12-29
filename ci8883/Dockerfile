FROM python:3.11-slim
RUN apt-get update -qq && apt-get install -y -qq ca-certificates util-linux >/dev/null && pip install -q requests
COPY restic /usr/local/bin/restic
RUN ln -sf /usr/local/bin/python3 /usr/bin/python && ln -sf /usr/local/bin/python3 /usr/bin/python3
