#!/usr/bin/env bash
# Fetch the restic release neurons/executor/Dockerfile pins (linux amd64), checksum-verified, into DIR/restic.
# Used by .github/workflows/test.yml to fill the restic cache the executor's real-restic tests run from.
# Usage: fetch-restic.sh DIR
set -euo pipefail
dest=$1
dockerfile="$(dirname "$0")/../../neurons/executor/Dockerfile"
ver=$(sed -n 's/^ARG RESTIC_VERSION=//p' "$dockerfile")
sha=$(sed -n 's/^ARG RESTIC_LINUX_AMD64_SHA256=//p' "$dockerfile")
[ -n "$ver" ] && [ -n "$sha" ] || { echo "no restic pin in $dockerfile" >&2; exit 1; }
mkdir -p "$dest"
curl -fsSLo "$dest/restic.bz2" "https://github.com/restic/restic/releases/download/v${ver}/restic_${ver}_linux_amd64.bz2"
echo "${sha}  $dest/restic.bz2" | sha256sum -c -
bunzip2 -f "$dest/restic.bz2"
chmod 0755 "$dest/restic"
test "$("$dest/restic" version | awk '{print $2}')" = "$ver"
