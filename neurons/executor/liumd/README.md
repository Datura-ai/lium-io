# liumd

The executor image installs the vendored `liumd-amd64` or `liumd-arm64` binary at
`/usr/local/bin/liumd`.

Both files are the unsigned build artifacts built from the liumd merged source `53ec538632a2`:

| binary | sha256 |
| --- | --- |
| `liumd-amd64` | `f33e66607056de5c95ce6f879ab7964c18f3287a07880af387394940983f31ea` |
| `liumd-arm64` | `57c66af5de6412e0b89c63994060e902e9bbebb64d5c0821b501553978177004` |

This build names a failed read of the executor container's environment as its own error,
instead of reporting the miner hotkey setting as missing. It also reports the data-root disk
usage fields.

This build is the single prover-only artifact (lium-platform#3453): the executor carries one
`liumd` binary that embeds the verifyx, matmul and gpusig provers, with no separate prover
libraries beside it.

It also adds the GPU identity facts to the machine scrape: `gpu_identity` with per-card UUID,
PCI address, the NVML and kernel source devices, and `nvml_error` when a card could not be read
fully. The validator consumes it only for the shadow comparison until the new binary is on the
fleet.

`provenance-amd64.json`/`provenance-arm64.json` are the same run's metadata, kept beside the
binaries for traceability. `manifest.json` is the validator refresh manifest: it names the
`build_sha` and the sha256 of each binary. The image digest is still the normal delivery trust
boundary.

Refresh both binaries and both provenance files from the same liumd source build.
