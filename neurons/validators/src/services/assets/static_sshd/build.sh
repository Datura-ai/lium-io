#!/bin/sh
# Build the pinned static OpenSSH for this machine's architecture into DIR (DAH-7425). CI runs it twice per
# architecture and compares the outputs with each other and with the committed copy in ./<arch>/.
# Usage: build.sh DIR
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
out="${1:?usage: build.sh DIR}"
set -a
. "$here/versions.env"
set +a
docker build --no-cache --pull --target out --output "type=local,dest=$out" \
    --build-arg ALPINE_IMAGE --build-arg APK_PACKAGES \
    --build-arg OPENSSL_VERSION --build-arg OPENSSL_SHA256 \
    --build-arg OPENSSH_VERSION --build-arg OPENSSH_SHA256 \
    --build-arg SOURCE_DATE_EPOCH \
    "$here"
cat "$out/SHA256SUMS"
