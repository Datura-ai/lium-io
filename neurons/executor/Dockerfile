# python:3.11-slim as published on 8 Sep 2026 (= 3.11-slim-trixie: Debian 13, OpenSSH 10.0), pinned by
# digest. The bare tag moved from Debian 12 to Debian 13 on its own and changed sshd's defaults under
# every executor (DAH-3236); a base bump is now a deliberate edit of this line, checked by sshd_setup.sh.
FROM python:3.11-slim@sha256:9534e5a8e315485d4061ed659af0fd78a284c015f9b73661b41d6bab25604534

ENV DEBIAN_FRONTEND=noninteractive
ENV ENV=prod
ENV PYTHONUNBUFFERED=1

WORKDIR /root/app

RUN apt-get update \
  && apt-get install -y --no-install-recommends \
     build-essential \
     bzip2 \
     ca-certificates \
     curl \
     e2fsprogs \
     fuse3 \
     git \
     gnupg \
     libffi-dev \
     libpq-dev \
     lsb-release \
     openssh-client \
     openssh-server \
     pkg-config \
     ssh \
     awscli \
     tar \
     util-linux \
  && install -m 0755 -d /etc/apt/keyrings \
  && curl -fsSL https://download.docker.com/linux/debian/gpg | gpg --dearmor -o /etc/apt/keyrings/docker.gpg \
  && chmod a+r /etc/apt/keyrings/docker.gpg \
  && echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] https://download.docker.com/linux/debian bookworm stable" | tee /etc/apt/sources.list.d/docker.list > /dev/null \
  && apt-get update \
  && apt-get install -y --no-install-recommends docker-ce-cli \
  && rm -rf /var/lib/apt/lists/* \
  && docker --version

# TARGETARCH (amd64 or arm64) is set by buildx; a plain `docker build` on an x86 host leaves it empty = amd64.
# arm64 is for GB300 / Grace hosts (docker_build.sh with PLATFORMS builds both).
ARG TARGETARCH
ARG RESTIC_VERSION=0.19.1
ARG RESTIC_LINUX_AMD64_SHA256=f415415624dcc452f2a02b8c33641791a8c6d6d3b65bbb3543fcf9a25151585c
ARG RESTIC_LINUX_ARM64_SHA256=a5f64aaab53d51e311fa3829124c5b703f2d14cf187d8640b6be3b2b49376465
RUN arch="${TARGETARCH:-amd64}" \
  && case "$arch" in amd64) sha="${RESTIC_LINUX_AMD64_SHA256}" ;; arm64) sha="${RESTIC_LINUX_ARM64_SHA256}" ;; *) echo "no restic pin for $arch" >&2; exit 1 ;; esac \
  && curl -fsSLo /tmp/restic.bz2 \
      "https://github.com/restic/restic/releases/download/v${RESTIC_VERSION}/restic_${RESTIC_VERSION}_linux_${arch}.bz2" \
  && echo "${sha}  /tmp/restic.bz2" | sha256sum -c - \
  && bunzip2 /tmp/restic.bz2 \
  && install -m 0755 /tmp/restic /usr/local/bin/restic \
  && rm -f /tmp/restic \
  && test "$(restic version | awk '{print $2}')" = "${RESTIC_VERSION}"

ARG GOCRYPTFS_VERSION=2.6.1
ARG GOCRYPTFS_LINUX_AMD64_SHA256=49b8c0eb0f6373b6ac99c394a52909d8478e74c08d0961527c1162967cc28c44
ARG GOCRYPTFS_LINUX_ARM64_SHA256=64576d550ab8af3f1dc729e93779540c5ecc00967d0185aae51a29a3755d86d0
RUN arch="${TARGETARCH:-amd64}" \
  && case "$arch" in amd64) sha="${GOCRYPTFS_LINUX_AMD64_SHA256}" ;; arm64) sha="${GOCRYPTFS_LINUX_ARM64_SHA256}" ;; *) echo "no gocryptfs pin for $arch" >&2; exit 1 ;; esac \
  && curl -fsSLo /tmp/gocryptfs.tgz \
      "https://github.com/rfjakob/gocryptfs/releases/download/v${GOCRYPTFS_VERSION}/gocryptfs_v${GOCRYPTFS_VERSION}_linux-static_${arch}.tar.gz" \
  && echo "${sha}  /tmp/gocryptfs.tgz" | sha256sum -c - \
  && tar -xzf /tmp/gocryptfs.tgz -C /usr/local/bin gocryptfs \
  && chmod 0755 /usr/local/bin/gocryptfs \
  && rm -f /tmp/gocryptfs.tgz \
  && gocryptfs --version

# pdm downloads Python 3.11.11 here (the base ships another 3.11 patch); pbs-installer 2026.10.25
# moved that download to httpx2 and fails with "You must install httpx2 to use this function"
# pdm/unearth pinned: unearth 0.19 (httpx2) breaks pdm install (executor-v1.157 build).
# pdm[locked]: pdm's own dependency pins; plain pdm took hishel 2.0.0, which crashes `pdm install` (DAH-5825)
RUN pip install "pdm[locked]==2.29.3" "unearth<0.19" "pbs-installer<2026.10.25"
ENV PDM_CHECK_UPDATE=false

COPY pyproject.toml pdm.lock README.md ./
COPY --from=datura . /datura

RUN pdm install --prod

# G1 phase-0 (DAH-2338) — NVIDIA confidential-compute GPU attestation stack.
# Deliberately OUTSIDE the pdm lock: the nv-ppcie-verifier dependency tree is
# heavy and fragile, so it lives in its own opt-in layer for CVM runner builds
# only. The single pin pulls nv_attestation_sdk, the local GPU verifier
# (cc_admin) and pynvml transitively — same pin as the private-ml-sdk reference.
#
# Install into an ISOLATED prefix and expose it to the pdm venv via a
# low-priority .pth. Installing into the venv directly downgrades pinned deps
# (typing_extensions/setuptools) and breaks pydantic; `pdm run pip install`
# targets the base interpreter, which the venv the executor runs in never sees.
ARG INSTALL_GPU_ATTESTATION=false
RUN if [ "$INSTALL_GPU_ATTESTATION" = "true" ]; then \
      pip install --target /opt/gpu-attest nv-ppcie-verifier==1.5.0 && \
      echo /opt/gpu-attest > /root/app/.venv/lib/python3.11/site-packages/gpu-attest.pth; \
    fi

COPY . .

# The liumd binary is the vendored CI artifact under neurons/executor/liumd, installed at the path
# the validator's SSH client runs. It arrives as the `liumd` named build context, so the per-arch
# binaries never enter an image layer. There is no manifest or source check at runtime; the image
# digest is the delivery trust boundary.
RUN --mount=type=bind,from=liumd,source=.,target=/tmp/liumd \
    case "${TARGETARCH:-amd64}" in \
      amd64) artifact=/tmp/liumd/liumd-amd64 ;; \
      arm64) artifact=/tmp/liumd/liumd-arm64 ;; \
      *) echo "no liumd artifact for ${TARGETARCH}" >&2; exit 1 ;; \
    esac \
  && install -m 0755 "$artifact" /usr/local/bin/liumd \
  && /usr/local/bin/liumd version

# The SSH server a pod gets when its image has none (validators/src/services/static_sshd.py). A new executor container
# without it takes a 26 MB upload from the validator while the renter waits; the validator checks these files the same way.
RUN --mount=type=bind,from=validator_assets,source=static_sshd,target=/tmp/static_sshd \
    case "${TARGETARCH:-amd64}" in arm64) arch=aarch64 ;; *) arch=x86_64 ;; esac \
  && cd "/tmp/static_sshd/$arch" \
  && dir="/var/lib/lium/static_sshd/$arch-$(sha256sum SHA256SUMS | cut -c1-16)" \
  && mkdir -p "$dir" \
  && cp -p * "$dir" \
  && cd "$dir" \
  && sha256sum -c SHA256SUMS

# arm64 takes the aarch64 builds (lib*-aarch64.so, from celium-gpu-verifier's aarch64 build) once they are
# vendored; until then the validator refuses ARM hosts with ARM_VERIFIER_NOT_AVAILABLE.
RUN for f in libdmcompverify libverifyx libinspector; do \
      if [ "${TARGETARCH:-amd64}" = arm64 ] && [ -e "/root/app/$f-aarch64.so" ]; then mv -f "/root/app/$f-aarch64.so" "/root/app/$f.so"; fi; \
    done \
  && rm -f /root/app/lib*-aarch64.so \
  && mv /root/app/libdmcompverify.so /usr/lib/ \
  && mv /root/app/libverifyx.so /usr/lib/ \
  && mv /root/app/libinspector.so /usr/lib/

# Remove existing SSH host keys
RUN rm -f /etc/ssh/ssh_host_*

RUN mkdir -p /etc/docker \
  && mkdir -p /etc/nvidia-container-runtime \
  && mkdir -p /root/.ssh

RUN useradd -m -s /bin/bash liumuser && \
    mkdir -p /home/liumuser/.ssh && \
    chmod 700 /home/liumuser/.ssh && \
    chown -R liumuser:liumuser /home/liumuser/.ssh

RUN echo 'AcceptEnv CONTAINER_NAME' >>/etc/ssh/sshd_config && \
    printf 'Match User liumuser\n    ForceCommand bash -c '"'"'[ -n "$CONTAINER_NAME" ] && exec docker exec -it "$CONTAINER_NAME" bash || { echo "CONTAINER_NAME not set"; exit 1; }'"'"'\n' >>/etc/ssh/sshd_config

# sshd limits (grace time, MaxStartups, per-source limits run.sh can turn off) via /etc/ssh/sshd_config.d/lium.conf,
# then `sshd -T` must accept the whole rendered config or the build fails (sshd_setup.sh says why).
RUN sh sshd_setup.sh

CMD ["bash", "run.sh"]
