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
`build_sha` and the sha256 of each binary. `manifest.json.sig` is the ed25519 signature over the
manifest's exact bytes, made by the liumd release key (ed25519:04d614eaf59dbbb8) when a `liumd-v*`
release is tagged. The validator's refresh pins that key, fetches the signature with the manifest and
installs nothing unless it verifies; a missing or foreign signature keeps the node's current binary.
The signed manifest also carries `release`, the release tag's X.Y.Z. The validator keeps the highest release it has
accepted, for each node and overall, and refuses a lower one, so an older signed manifest cannot roll nodes back.
It records that release before it installs anything, and installs nothing when it cannot. The validator image
also carries this `manifest.json` and its signature, and the release of that copy is a floor a Redis flush cannot
lower, so vendoring a signed release here raises it with no other edit.
The image digest is still the normal delivery trust boundary.

Refresh both binaries, both provenance files, `manifest.json` and `manifest.json.sig` together from
the same signed liumd release.
