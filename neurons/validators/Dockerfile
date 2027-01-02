ARG BASE_IMAGE=python:3.11-slim

# DAH-6804/DAH-6980: every build passes the executor_setup build context (neurons/executor); no placeholder stage, so a
# build without it fails instead of shipping an image whose SysboxLayerResetCheck installs nothing
FROM $BASE_IMAGE

RUN apt-get update \
  && apt-get install -y make wget gcc openssh-client g++ \
  && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# DAH-7307: every prod build of this file passes PROTOCOL_RELEASE_GATE=1 (docker_build.sh for latest, the deployment's
# prod stack), so a validator on a newer protocol than the prod backend fails to build; staging and dev pass nothing
ARG PROTOCOL_RELEASE_GATE=0
COPY protocol_release_gate.py validator_protocol backend_protocol_in_prod unreleased_protocol_changes ./
RUN if [ "$PROTOCOL_RELEASE_GATE" = "1" ]; then python3 protocol_release_gate.py; fi

# pdm[locked]: pdm's own dependency pins; plain pdm took hishel 2.0.0, which crashes `pdm install` (DAH-5825)
RUN pip install "pdm[locked]==2.29.3" "unearth<0.19"
ENV PDM_CHECK_UPDATE=false

COPY pyproject.toml pdm.lock README.md ./
COPY --from=datura . /datura

RUN pdm lock --check
RUN pdm install --prod

COPY . .
# the scripts the validator writes onto an executor and runs there (src/services/executor_payload.py), taken from the
# executor sources at build (src/ of the executor_setup context): what runs on a node never comes from a path the node reports
COPY --from=executor_setup src/ src/executor_payloads/
# DAH-6804: SysboxLayerResetCheck runs this script's --install-layer-reset on Sysbox hosts (context: neurons/executor)
COPY --from=executor_setup nvidia_docker_sysbox_setup.sh /app/executor_setup/
# the pod's run_jupyter.sh, the apt-lock-aware one, whatever executor version the node runs (docker_service)
COPY --from=executor_setup run_jupyter.sh /app/executor_setup/
# loaded in pods without the server's lowest-UUID GPU (docker_service); gnu11 keeps it loadable on Ubuntu 20.04's glibc
RUN gcc -std=gnu11 -O2 -shared -fPIC -s -o /app/executor_setup/liblium-nvenc.so src/services/assets/nvenc_own_gpus.c

RUN mv libdmcompverify.so /usr/lib/
RUN mv libverifyx.so /usr/lib/
RUN mv libinspector.so /usr/lib/
# the aarch64 builds the validator checks ARM executors against (core/checksums.arch_lib_path)
RUN for f in lib*-aarch64.so; do [ ! -e "$f" ] || mv "$f" /usr/lib/; done

ENV ENV=prod
ENV USE_TORCH=0
ENV PYTHONUNBUFFERED=1
# a crash in native code prints the Python stack instead of a bare exit code
ENV PYTHONFAULTHANDLER=1
# websockets reconnect backoff (pdm.lock pins 16.1, which reads these at import): after a backend restart the
# connector must be back within the backend's 10 s rent wait; the default grows to 90 s (55.6 s waits seen 12 Nov)
ENV WEBSOCKETS_BACKOFF_INITIAL_DELAY=1 WEBSOCKETS_BACKOFF_MIN_DELAY=1 WEBSOCKETS_BACKOFF_MAX_DELAY=8

CMD ["bash", "run.sh"]
