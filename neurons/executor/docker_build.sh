#!/bin/bash
set -eo pipefail

# ── Terminal colors & symbols ──────────────────────────────────────────────────
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
MAGENTA='\033[0;35m'
BOLD='\033[1m'
DIM='\033[2m'
RESET='\033[0m'

SYM_OK="✔"
SYM_ERR="✖"
SYM_ARROW="➜"
SYM_INFO="ℹ"
SYM_WARN="⚠"
SYM_STAR="✦"
SYM_BUILD="🔨"
SYM_DONE="🎉"

# ── Logging helpers ────────────────────────────────────────────────────────────
log_header() {
  local title="$1"
  local width=60
  local line
  line=$(printf '═%.0s' $(seq 1 $width))
  echo -e "\n${BOLD}${BLUE}${line}${RESET}"
  echo -e "${BOLD}${BLUE}  ${SYM_STAR}  ${title}${RESET}"
  echo -e "${BOLD}${BLUE}${line}${RESET}"
}

log_step() {
  echo -e "\n${CYAN}${SYM_ARROW}  ${BOLD}$1${RESET}"
}

log_success() {
  echo -e "${GREEN}  ${SYM_OK}  $1${RESET}"
}

log_info() {
  echo -e "${DIM}  ${SYM_INFO}  $1${RESET}"
}

log_warn() {
  echo -e "${YELLOW}  ${SYM_WARN}  $1${RESET}"
}

log_error() {
  echo -e "${RED}  ${SYM_ERR}  ERROR: $1${RESET}" >&2
}

log_kv() {
  printf "${DIM}  %-28s${RESET}${BOLD}%s${RESET}\n" "$1" "$2"
}

# ── Resolve script directory ───────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_OVERRIDE_FILE="${SCRIPT_DIR}/src/core/config_override.py"

# ── Banner ─────────────────────────────────────────────────────────────────────
log_header "Lium Executor — Image Build"
echo -e "${DIM}  Script  : ${BASH_SOURCE[0]}${RESET}"
echo -e "${DIM}  Date    : $(date -u '+%Y-%m-%d %H:%M:%S UTC')${RESET}"

# ── Validate required environment variables ────────────────────────────────────
log_step "Validating environment variables"

missing=()
[[ -z "${TAG:-}" ]] && missing+=("TAG")

if [[ ${#missing[@]} -gt 0 ]]; then
  log_error "The following required environment variables are not set:"
  for var in "${missing[@]}"; do
    echo -e "    ${RED}•  ${var}${RESET}" >&2
  done
  echo -e "\n${YELLOW}  Usage example:${RESET}"
  echo -e "  ${DIM}TAG=latest [VALIDATOR_HOTKEY_SS58=<hotkey> [VALIDATOR_NEXT_HOTKEY_SS58=<hotkey>] [VALIDATOR_SSH_SOURCES=<ip,ip>]] bash docker_build.sh${RESET}\n"
  exit 1
fi

log_success "All required environment variables are set"
log_kv "TAG:" "${TAG}"

# IMAGE_REPO_SUFFIX=-dev (every executor_cd_dev dispatch) pushes to
# daturaai/compute-subnet-executor-dev; unset, the release repository.
IMAGE_NAME="daturaai/compute-subnet-executor${IMAGE_REPO_SUFFIX:-}:${TAG}"

# ── Optionally generate config_override.py ────────────────────────────────────
log_step "Validator hotkey configuration"

# DAH-3394: VALIDATOR_NEXT_HOTKEY_SS58 is the hotkey the validator rotates to; the image accepts
# both while it is set. An override always names `current`: config.py (DAH-3114) reads
# `_VALIDATOR_HOTKEY_SS58` from any override module it finds and treats its absence as a broken
# build, so a rotation build passes both variables.
if [[ -n "${VALIDATOR_NEXT_HOTKEY_SS58:-}" && -z "${VALIDATOR_HOTKEY_SS58:-}" ]]; then
  log_error "VALIDATOR_NEXT_HOTKEY_SS58 is set but VALIDATOR_HOTKEY_SS58 is not; a rotation build names both hotkeys"
  exit 1
fi
if [[ -n "${STAGING_TRUST_OWNER_SS58:-}" && -z "${VALIDATOR_HOTKEY_SS58:-}" ]]; then
  log_error "STAGING_TRUST_OWNER_SS58 is set but VALIDATOR_HOTKEY_SS58 is not; only a non-prod build names a staging owner"
  exit 1
fi
if [[ -n "${VALIDATOR_HOTKEY_SS58:-}" || -n "${VALIDATOR_NEXT_HOTKEY_SS58:-}" ]]; then
  log_info "VALIDATOR_HOTKEY_SS58 / VALIDATOR_NEXT_HOTKEY_SS58 set — generating config_override.py"
  : > "${CONFIG_OVERRIDE_FILE}"
  if [[ -n "${VALIDATOR_HOTKEY_SS58:-}" ]]; then
    echo "_VALIDATOR_HOTKEY_SS58 = \"${VALIDATOR_HOTKEY_SS58}\"" >> "${CONFIG_OVERRIDE_FILE}"
    log_kv "Validator hotkey:" "${VALIDATOR_HOTKEY_SS58}"
  fi
  if [[ -n "${VALIDATOR_NEXT_HOTKEY_SS58:-}" ]]; then
    echo "_VALIDATOR_NEXT_HOTKEY_SS58 = \"${VALIDATOR_NEXT_HOTKEY_SS58}\"" >> "${CONFIG_OVERRIDE_FILE}"
    log_kv "Next validator hotkey:" "${VALIDATOR_NEXT_HOTKEY_SS58}"
  fi
  # I-78: the non-prod validator's egress addresses (comma-separated); unset = no ssh source pin
  if [[ -n "${VALIDATOR_SSH_SOURCES:-}" ]]; then
    echo "_VALIDATOR_SSH_SOURCES = \"${VALIDATOR_SSH_SOURCES}\"" >> "${CONFIG_OVERRIDE_FILE}"
    log_kv "Validator ssh sources:" "${VALIDATOR_SSH_SOURCES}"
  fi
  # the staging owner key whose signed messages this non-prod build follows (unset = message trust stays off)
  source "${SCRIPT_DIR}/../../scripts/staging_trust_override.sh"
  staging_trust_override "${CONFIG_OVERRIDE_FILE}"
  log_success "Generated: ${CONFIG_OVERRIDE_FILE}"
else
  log_warn "Neither VALIDATOR_HOTKEY_SS58 nor VALIDATOR_NEXT_HOTKEY_SS58 is set — skipping config_override.py generation"
  if [[ -f "${CONFIG_OVERRIDE_FILE}" ]]; then
    existing_hotkeys=$(python3 -c "import ast, sys; tree=ast.parse(open('${CONFIG_OVERRIDE_FILE}').read()); [sys.stdout.write(n.targets[0].id.strip('_') + '=' + n.value.value + ' ') for n in ast.walk(tree) if isinstance(n, ast.Assign)]" 2>/dev/null || true)
    log_info "Using existing config_override.py"
    [[ -n "$existing_hotkeys" ]] && log_kv "Validator hotkeys:" "${existing_hotkeys}"
  else
    log_info "No config_override.py found — will use hardcoded default in config.py"
  fi
fi

# ── Build executor Docker image ────────────────────────────────────────────────
log_step "${SYM_BUILD}  Building executor image"
log_kv "Image name:"    "${IMAGE_NAME}"
log_kv "Dockerfile:"    "Dockerfile"
log_kv "Build context:" "${SCRIPT_DIR}"
echo ""

# PLATFORMS (e.g. linux/amd64,linux/arm64) builds one multi-arch image with buildx, published as an OCI index (the validator
# digest reader accepts it). CD does not set it yet: ARM nodes still need the blockers listed in lium-io#1838.
# buildx cannot load a multi-platform image into the local store, so it goes to an OCI archive that
# docker_publish.sh pushes; unset, a plain single-arch build as before.
if [[ -n "${PLATFORMS:-}" ]]; then
  docker buildx build \
    --platform "${PLATFORMS}" \
    --provenance=false \
    --build-context datura=../../datura \
    --build-context liumd="${SCRIPT_DIR}/liumd" \
    --build-context validator_assets="${SCRIPT_DIR}/../validators/src/services/assets" \
    --output "type=oci,dest=${OCI_ARCHIVE:-/tmp/executor.oci.tar}" \
    "${SCRIPT_DIR}"
else
  docker build \
    --build-context datura=../../datura \
    --build-context liumd="${SCRIPT_DIR}/liumd" \
    --build-context validator_assets="${SCRIPT_DIR}/../validators/src/services/assets" \
    --tag "${IMAGE_NAME}" \
    "${SCRIPT_DIR}"
fi

# ── Success summary ────────────────────────────────────────────────────────────
log_header "${SYM_DONE}  Build Complete"
echo -e "${GREEN}${BOLD}"
log_kv "Executor image:" "${IMAGE_NAME}"
echo -e "${RESET}"
