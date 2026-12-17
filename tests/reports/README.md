# Signed liumd observation pilot

Use a disposable machine. The collector and sender are opt-in. No production ingress, automatic enrollment or scoring integration is provided. Existing SSH verification stays independent.

## Components

- Build the matching `liumd` from the lium-platform worktree under `apps/liumd` with the normal prover assets. Verify `liumd telemetry` locally. The stock executor image does not yet ship this subcommand. Use a separate test executable on the disposable copy only. Use the normal pinned executor image process for an approved release.
- Run the independent ASGI service with a private Redis 7+ instance using binary replies, no persistence and no eviction. It requires no validator settings, wallet or backend connection. Configure a dedicated HTTPS origin, no path or trailing slash. Terminate TLS on the service or an authenticated ingress. Expose only POST /v1/liumd-reports. Limit request rate and connections at the edge before exposing it outside a copy.
- For the copy, verify the public Ed25519 host key and miner/executor registration independently before pinning. Never send the private key. A trusted operator can use the pin and revoke commands below. Pins expire after 24 hours. Pinning is one-to-one. Revoke before rotation. Use a separate key for a replacement machine. Fleet rollout requires current registration lifecycle integration. A signature verifies possession of the key, never truth of the readings.
- Enable `LIUMD_REPORT_ORIGIN` on the executor only after pinning. Its lifespan task reads the existing host key and calls `/usr/local/bin/liumd telemetry` with a five-second deadline. Empty origin disables sending. A random initial delay spreads starts across 30 seconds. Each tick uses one HTTPS POST with redirects disabled and a five-second timeout. A failed report is discarded.
- The receiver verifies the SHA-256 fingerprint header against the binding, then checks Ed25519 over `lium-reports/v1`, newline, configured origin, newline and the exact JSON body. The report includes the collection start in epoch milliseconds. The receiver uses Redis time, a five-second future tolerance, a 25-second minimum sample spacing and an upper age of 90 seconds. A separate last-seen timestamp expires 90 seconds after measurement, including across revocation and re-registration. HTTP 204 confirms the write. Other outcomes include 401 signature, 403 binding, 409 duplicate, 413 size, 415 encoding, 422 schema or age, 429 spacing and 503 unavailable.
- Both validator consumers can use `await ObservationStore(redis).latest(Registration(miner, executor_uuid))` with read-only access. The result is a Received record, or None for no fresh authorized sample. Redis errors propagate as store failures. Neither is evidence of an outage. There is no FAST scheduler, automatic full-cycle action or feedback to validation in this pilot.

## Local verification

Use the validator PDM environment and a separate Redis database. From the lium-io root run the following in a shell. The environment must trust the local certificate. Linux with access to the host PID namespace and the Docker socket gives the most complete local sample. Use a test machine you control.

```bash
export ROOT="$PWD"
export PYTHONPATH="$ROOT/datura:$ROOT/neurons/executor/src:$ROOT/neurons/validators/src"
export LIUMD_TEST_BINARY=/absolute/path/to/test/liumd
export LIUMD_REPORT_ORIGIN=https://127.0.0.1:18769
export TRIAL=$(mktemp -d)
export LIUMD_REPORT_REDIS="unix://$TRIAL/redis.sock"
export SSL_CERT_FILE="$TRIAL/cert.pem"
openssl req -x509 -newkey rsa:2048 -nodes -keyout "$TRIAL/key.pem" -out "$SSL_CERT_FILE" -days 1 -subj /CN=localhost -addext 'subjectAltName=IP:127.0.0.1'
redis-server --port 0 --unixsocket "$TRIAL/redis.sock" --unixsocketperm 700 --save '' --appendonly no --daemonize yes --dir "$TRIAL" --pidfile "$TRIAL/redis.pid" --logfile "$TRIAL/redis.log"
cd "$ROOT/neurons/validators"
pdm run uvicorn liumd_reports.receiver:create_app --factory --host 127.0.0.1 --port 18769 --ssl-certfile "$SSL_CERT_FILE" --ssl-keyfile "$TRIAL/key.pem" --limit-concurrency 128 --no-access-log &
receiver=$!
```

Wait for Uvicorn startup, then run the integration tests. The periodic test waits through a real expiration. All test registrations and signing keys are generated locally.

```bash
TEST_LIUMD_RECEIVER=1 pdm run pytest "$ROOT/tests/reports" -q
kill "$receiver"
redis-cli -s "$TRIAL/redis.sock" shutdown nosave
rm -f "$TRIAL/key.pem"
```

Manual registration on an isolated copy uses the same validator environment.

```bash
pdm run python -m liumd_reports.register pin "$MINER_HOTKEY" "$EXECUTOR_UUID" "$HOST_PUBLIC_KEY_FILE"
pdm run python -m liumd_reports.register revoke "$MINER_HOTKEY" "$EXECUTOR_UUID" "$HOST_PUBLIC_KEY_FILE"
```

## Test image

The sender keeps one local disk counter snapshot in memory. It sends read_await_ms and write_await_ms (queueing plus service time per completed operation) and avg_queue_depth (waiting and active requests) across whole devices over disk_latency_interval_ms, normally 30 seconds. It divides summed time by summed completions separately for reads and writes. No completion means unknown latency for that direction. On startup, a boot or device change or a counter reset, the interval and derived fields are null. Device names and cumulative counters stay local. Use matching collector and sender builds. Apply backend migrations 026 and 027 and upgrade the receiver and backend before enabling new reports.

Use the two matching Linux test builds from the liumd change in an isolated build context. Verify their checksums locally. Keep the release manifest and installed production executables unchanged. The opt-in sender needs a binary that implements telemetry.

```bash
docker build --build-context datura="$PWD/datura" --build-context liumd="$COLLECTOR_DIR" -t dah-8406-executor neurons/executor
docker run --rm --network none dah-8406-executor /usr/local/bin/liumd telemetry
```

The collector directory contains liumd-amd64 and liumd-arm64. Test executables must not be published as releases.

## Optional history

Use a compatible backend and matching protocol before configuring the connector. The receiver defaults to latest only. LIUMD_HISTORY_LIMIT sets the maximum number of entries in the private Redis stream (0 disables appends). LIUMD_HISTORY_REDIS on the connector points to that instance with a separate credential. Grant only history access to the connector. Keep binding changes operator-only. Give latest readers read-only access to binding presence and latest.

Each event is limited to 16 KiB. Allow at least that many bytes times the entry cap plus overhead, the latest reports (up to 64 KiB each), registrations and replay timestamps. Use no eviction and leave headroom. An instance restart loses everything including bindings. The receiver and connector trim entries older than 15 minutes during writes and reads. Inspect reports:history:counts for expired, trimmed and invalid entries. A stalled connector can lose observations.

The authenticated connector sends at most 100 observations or 256 KiB in one frame. A local send retires the included IDs. There is no backend reply. A disconnect during retirement can repeat a batch. A downstream failure after send can lose one. No rental operation depends on history.

The allowlist in projection.py includes the registered identity, measurement and receipt times, boot ID, collection duration, uptime, CPU busy percentage and load, available and total RAM, disk capacity, byte and operation rates, busiest disk percentage, network rates and counters, process and container counts and GPU readings by UUID. Units are encoded in the field names. Disk rates, busy percentage, network and CPU deltas cover the short io_interval_ms in one collection. Missing values stay null. No process details, labels, container names or images enter history.
