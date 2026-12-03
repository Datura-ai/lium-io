# liumd

The executor image installs the vendored `liumd-amd64` or `liumd-arm64` binary at
`/usr/local/bin/liumd`.

Both files are the unsigned build artifacts built from the liumd merged source `8beb97441bf9`:

| binary | sha256 |
| --- | --- |
| `liumd-amd64` | `fd5c40a068097ce8b16c77d868a89593dc1ce593089d0ae65487581ebb319bb5` |
| `liumd-arm64` | `3d1cc8f94a25bedc9660a461cf19228f9484fe913ee243c92ce3c28954e9dceb` |

The executor carries one `liumd` binary; the provers it uses are embedded in it, with no separate
prover libraries beside it in the image.

`provenance-amd64.json`/`provenance-arm64.json` are the same build's metadata, kept beside the
binaries for traceability. `manifest.json` is the validator refresh manifest: it names the
`build_sha` and the sha256 of each binary. The image digest is still the normal delivery trust
boundary.

Refresh both binaries and both provenance files from the same liumd source build.
