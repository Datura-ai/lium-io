FROM python:3.12-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Copy dependency files; the shared datura library comes in as a build context (docker_build.sh)
COPY pyproject.toml pdm.lock* ./
COPY --from=datura . /datura

# Install PDM and dependencies
# pdm[locked]: pdm's own dependency pins; plain pdm took hishel 2.0.0, which crashes `pdm install` (DAH-5825); pinned so a new pdm release cannot change the image
RUN pip install --no-cache-dir "pdm[locked]==2.30.0" && \
    pdm install --prod --frozen-lockfile --no-editable

# Copy source code
COPY src/ ./src/

# Set environment variables
ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1

# Run watchtower
CMD ["pdm", "run", "src/watchtower.py"]
