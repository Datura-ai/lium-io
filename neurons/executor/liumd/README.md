# liumd

The executor image installs the vendored `liumd-amd64` or `liumd-arm64` binary at
`/usr/local/bin/liumd`.

Both files are the unsigned build artifacts built from the liumd merged source `ece5adf0f9ae`:

| binary | sha256 |
| --- | --- |
| `liumd-amd64` | `eb78474b217d9d32497f86252a144220a08cc7dcdf5fea2779da5d37e1cd0e7c` |
| `liumd-arm64` | `1f4bdad5443d3986f37a9863c2cbdaf0fa76220e1c23aa07df43e4227a2ab305` |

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
