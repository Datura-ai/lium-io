# liumd

The executor image installs the vendored `liumd-amd64` or `liumd-arm64` binary at
`/usr/local/bin/liumd`.

Both files are the unsigned build artifacts built from the liumd merged source `8beb97441bf9`:

| binary | sha256 |
| --- | --- |
| `liumd-amd64` | `fd5c40a068097ce8b16c77d868a89593dc1ce593089d0ae65487581ebb319bb5` |
| `liumd-arm64` | `3d1cc8f94a25bedc9660a461cf19228f9484fe913ee243c92ce3c28954e9dceb` |

This build is the single prover-only artifact (lium-platform#3453): the executor carries one
`liumd` binary that embeds the verifyx, matmul and gpusig provers, with no separate prover
libraries beside it. It also carries the GPU identity facts in the machine scrape: `gpu_identity`
with per-card UUID, PCI address, the NVML and kernel source devices, and `nvml_error` when a card
could not be read fully.

Since the `ece5adf0f9ae` build it adds:

- the disk where Docker's containerd image store keeps containers is measured, with the data-root
  fields kept apart and a content-store read error of its own (lium-platform#3472)
- a Sysbox capability test that times out reports `Test command timed out.` instead of a missing
  runtime, and every capability test records how long it took (lium-platform#3740)
- a failed container env read names the failure instead of reporting the miner hotkey as unset
  (lium-platform#3656)

`provenance-amd64.json`/`provenance-arm64.json` are the same run's metadata, kept beside the
binaries for traceability. `manifest.json` is the validator refresh manifest: it names the
`build_sha` and the sha256 of each binary. The image digest is still the normal delivery trust
boundary.

Refresh both binaries and both provenance files from the same liumd source build.
