# e2e — the subnet loop on one machine

A real executor (`neurons/executor`, this checkout) on its own docker daemon, a real miner (`neurons/miners`) that
owns it, and the validator's own services (`neurons/validators/src`) driving them the way `Validator.sync` and the
connector do — sign in over REST, install the cycle's SSH key through the miner, SSH in, upload and run the
obfuscated scrape, walk the check pipeline, publish the verdict, rent a container, tear it down. The only thing
missing is the chain: the subtensor client is never connected, the miner never syncs, and the hotkeys are three
throwaway keys derived from BIP-39 test vectors (`stack.env`). Everything else is the code that runs in production.

CI runs it in the merge queue once the queue is enabled (`.github/workflows/test.yml`, job **`e2e-gate`**, routed by
`.github/actions/changed-packages`): the queued group runs the gate on the merged tree, and an approved PR reports the
required check as deferred. With the queue off (`MERGE_QUEUE_ENABLED` unset), it runs as before: on every approved PR
that touches a neuron, `datura/`, `.github/` or `e2e/` (it starts with the approving review and reruns on each push
after it, and a push to `main` runs it when the push changed one of those); a PR that touches none of those, or only a
neuron's own `tests/`, skips it, and `tests-ok` reports green either way. lium-platform#186 (not merged) adds the same
gate for the platform side (its stub validator/executor stand in for this repo); together they cover the loop from the
renter's `lium up` to the container on the provider's host.

## The stack (`docker-compose.e2e.yml`)

| service | image | role |
|---|---|---|
| `dind` | `docker:27-dind` + a no-op `nvidia-container-runtime-hook` (`dind/`) | the executor host's dockerd. Rental containers land here and publish their ports on this address — which is also the executor's, because the executor shares this network namespace like an executor shares its host's. The hook lets `docker run --gpus …` start a GPU-less container on a runner with no GPU |
| `executor` | built from `neurons/executor` | the real executor: FastAPI on :8001 (`/version`, `/upload_ssh_key`, …), sshd on :2222 — the port it advertises (`E2E_EXECUTOR_SSH_PORT`; the compose `command:` writes it into `sshd_config.d`, since the stack has no docker port map to bridge :22), `/var/run/docker.sock` = dind's socket (bind-mounted, as a provider's host socket is). Trusts the e2e validator through `executor/trust_anchor.py` (mounted as `core/config_override.py`) (the mechanism the `:dev` images use) and the e2e miner through `MINER_HOTKEY_SS58_ADDRESS` |
| `miner` + `miner-db` | built from `neurons/miners`, Postgres 15 | the real miner: wallet from the stack mnemonic (`run.sh`), `alembic upgrade head`, uvicorn. `DEBUG_SKIP_SYNC_FLOW` keeps it off the chain; trusts the e2e validator through `miner/trust_anchor.py` (mounted as `core/config_override.py`, as the executor's; the real registration check, not the debug bypass). `miner/seed.sql` gives it two executors: the stack's and one nobody answers on |
| `redis`, `val-db` | Redis 7, Postgres 15 | the validator's stores (`MACHINE_SPEC_CHANNEL` is where verdicts go) |
| `tester` | `tester/Dockerfile` = `FROM` the image compose builds from `neurons/validators/Dockerfile` (the build-only `validator` service) + pytest | the validator. Each suite is one `docker compose run tester pytest tests/<suite>`; the suites import `services.ioc` and call `MinerService` / `TaskService` / `DockerService` directly |

Addresses are fixed on the `172.30.0.0/24` compose network (`stack.env`) because the miner stores executors by IP.

## Run it

Needs Docker with compose v2 (`additional_contexts: … service:validator` → v2.33+), `make`, ~8 GB of disk for the images. Docker-only:
`dind` is privileged. A CI runner, a dev box or an EC2 sandbox, or a Lium DinD pod; not a laptop.

```sh
cd e2e
make e2e          # build, up (+seed), the three suites, down
make e2e-full     # the merge gate exactly as CI runs it (gate.sh, below)
make build up     # keep the stack for test-writing; `make test-protocol` etc.; `make logs`; `make down`
E2E_GPU=1 make e2e-full   # on a GPU host: the executor uses this machine's dockerd + GPUs (docker-compose.gpu.yml)
```

`E2E_GPU` comes from the environment (`E2E_GPU=1 make …`, not a line in `stack.env`: a value there would override the
caller's). On a GPU host the executor shares the host network, so its sshd cannot take :22 (a Lium pod's own sshd
holds it); it listens on `E2E_EXECUTOR_SSH_PORT` (2222) the same way the CPU path does — the compose `command:`
configures sshd's `Port` from `SSH_PORT`, and `tests/protocol` checks the SSH banner on the advertised port every run.
With host networking the executor's :8001 and sshd :2222 bind on every interface of the box, the hotkeys it trusts are
the public test-vector keys from `stack.env` and the container holds the host's docker socket — run `E2E_GPU=1` only
where those two ports are not reachable from outside (a Lium pod, a firewalled dev box), never on a provider's
production host. **The GPU path has not been run yet** — CI and the loop's runs are the CPU path; what it is meant to
prove is marked below.

`make up` is idempotent (`--wait` on every healthcheck, seed is `ON CONFLICT DO NOTHING`). Measured on the local
compose path (`make build`, a daemon that keeps its layers): cold build 136 s on 16 vCPU (sandbox EC2) and 155 s on the
4-vCPU GitHub runner, warm build ≈ 1 s; the whole gate ≈ 3 min warm (170 s on EC2) and ≈ 6 min cold (5m49s in CI). The
`e2e-gate` job's sticky comment on the PR carries the per-stage times of the latest run; a merge-group run has no PR
to comment on and leaves them in its `e2e-gate-*` artifact.

`E2E_CACHE=gha make build` (what CI sets; `gha` is the only value the Makefile's `scope=` attributes fit) builds the five
compose images with one `docker buildx bake` over the same compose file(s), one GitHub Actions cache scope per image
(`e2e-dind`, `e2e-executor`, `e2e-miner`, `e2e-validator`, `e2e-tester`; `mode=max`, `ignore-error=true` on the export),
and `--load`s them onto the daemon under the same `image:` tags. Unset (the default here and on the GPU path), `make build`
is `docker compose build` as before. A CI runner starts with an empty daemon, so before this every run rebuilt every layer
(`gate: build` p50 171 s, p90 191 s over the 39 green runs of 15–16 Sep 2026); with the cache a run rebuilds only the
layers its diff touches: a change under a neuron's source re-runs that image's `COPY . .` and what follows; a change to
its `pyproject.toml`/`pdm.lock` or to `datura/` (copied before `pdm install` in all three Dockerfiles) re-runs
`pdm install` too. Measured on lium-io#1384: the first run, empty cache, built in 213 s (slower than before: the five
cache exports, 1.63 GB, and the `--load` of five tarballs are inside the step); the second run, cache warm and no
Dockerfile input changed, built in 61 s (36 layers `CACHED`; the 61 s is the five cache-manifest imports, the blob
downloads and the five `--load`s) and the whole `e2e-gate` job took 4 min 20 s against 6 min 57 s cold. The gha backend
needs the Actions cache URL and token in the environment and a builder that can export cache: `test.yml` adds
`docker/setup-buildx-action` and `crazy-max/ghaction-github-runtime` before `gate.sh` for that. `make build` also builds the
`pod` image on the host (cache scope `e2e-pod`) and `seed` loads it onto the executor host's dockerd (dind; on the GPU
path the executor uses the host's daemon, which already has it), so `make up` needs a `make build` first. `seed` also
pushes it to a registry (`registry:2`, `e2e-registry`) on that daemon's loopback, `E2E_POD_REGISTRY`: the validator
starts an image already on the host only once a registry confirms the rent may read it. Cache reads follow the
Actions cache rules: a `pull_request` run reads the entries of its merge ref (`refs/pull/N/merge`) and of main, and
writes to its merge ref; a push to main writes main's, which every later PR reads.

## The merge gate (`make e2e-full` = `gate.sh`, CI job `e2e-gate`)

The same shape as the gate lium-platform#186 adds for the platform side (not merged; that version also caps the whole
run with a `T_TOTAL` budget): build → up → every `tests/<name>` suite → logs → down, each under GNU `timeout`
(`T_BUILD` 25m, `T_UP` 8m, `T_SUITE` 20m per suite, SIGKILL 30 s after SIGTERM), every suite run even after one
fails, `artifacts/` holding `timings.txt`, `summary.md`, `<suite>-junit.xml`, `compose.log`, `compose-ps.txt`,
`executor-docker-ps.txt` and the suites' JSON dumps on every exit the script takes itself (the per-step ceilings sum
to more than the CI step's 55 minutes, so a build and two suites all at their ceiling would be killed from outside
before the summary is written; the PR comment then says so). CI uploads the directory on every run and, on a PR run,
posts `summary.md` as one sticky PR comment. A new suite = `tests/<name>/` + nothing else (`test-%` in the Makefile).

## What the suites prove

**`tests/protocol`** — the wire contract, accepted for the right keys and refused for everything else:
executor `/version`; the miner lists both seeded executors for the validator's signed `POST /executors` and refuses a
stranger's signature under the validator's hotkey (401); the four REST headers (`AuthenticationPayload`) are
accepted, the miner installs the key on the executor and the key opens it over SSH, `ssh-pubkey-remove` closes it
again; a stranger's signature → 401, an unregistered validator → 403, a stale or future timestamp → 401, headers
naming another miner → 403; on the executor, the miner+validator double signature is accepted
(`/upload_ssh_key` → SSH coordinates → SSH works → `/remove_ssh_key`), a spoofed validator signature → 401, a spoofed
miner signature → 401/403, a substituted public key (#744) → 400/401. The stack's executor enforces the miner binding
(`REQUIRE_MINER_BOUND_SSH_KEY=true`, `executor/e2e.env`), so every suite proves the validator and the miner send it: a
key bound to the pool hotkey (`E2E_POOL_HOTKEY`) is accepted, one bound to another miner, one without a binding and a
binding a stranger signed → 403. A fresh dated nonce is accepted; a stale one, a stripped one and a swapped one → 401.

**`tests/cycle`** — `MinerService.request_job_to_miner` (the REST path `lium mine` providers are on):
the pyarmor+PyInstaller scrape build, key install through the miner, SSH, scrape upload + run, the check pipeline,
a `JobResult` for OUR executor (not the synthetic `1111…` failure), with the deterministic verdict for the host — on
a GPU-less runner the scrape runs and fails on the executor (its stderr comes back in the event) and the pipeline
halts with **`SCRAPE_FAILED_ON_HOST`**, score 0, "GPU unverified" (a provider whose driver is gone gets exactly this today;
known verdicts below); with `E2E_GPU=1` the suite expects `gpu_count ≥ 1` and a model (not yet observed — see above). Then
`publish_machine_specs` → the `MACHINE_SPEC_CHANNEL` message the connector relays to the platform, with the fields
the platform reads (`executor_uuid`, `score`, `log_text`, `incentive_reasons`, …). Failure paths: the seeded
offline executor is dropped by the miner within its timeout and never scored while the live one is; an unreachable
miner yields the synthetic failed result in seconds, not a hung cycle; `SysboxRequiredCheck` is in the pipeline
and its refusal is `SYSBOX_REQUIRED_MISSING` (the requirement is always on; neither a CI box nor a Lium pod can run
sysbox, and on a GPU-less runner the scrape halts the pipeline before the check, so bare metal is the only place the
AVAILABLE verdict can be observed).

**`tests/rental`** — `ContainerService.handle_container`: `ContainerCreateRequest` for the executor → a container from
`pod/Dockerfile` (ubuntu + openssh-server; `seed` loads it onto the executor's dockerd) with the renter's key,
`ContainerCreated` with the port map; the renter's key opens the pod on the executor's address (what `lium exec`
does); no `/dev/nvidia0` inside on a GPU-less host (with `E2E_GPU=1` the suite expects `nvidia-smi -L` to list GPUs — not yet observed);
`ContainerDeleteRequest` → `ContainerDeleted` and the port is closed. A create for an executor the miner does not own
→ `FailedContainerRequest`, fast. A delayed duplicate of a create the platform has not recorded yet → `RentingInProgress`,
and the first pod keeps its container; a re-sent create that meets its own leftover `pod_<id>` replaces it and runs; a
customer create on a node running a `filler_*` container removes the filler and starts the pod.

Also, each in its own file beside the suite's main one: the executor's public `GET /miner-identity` names the
configured miner hotkey and echoes a hex nonce (422 without one), and `GET /update-status` answers 200 without a
signature (`tests/protocol/test_executor_public_routes.py`); with `UNREACHABLE_EXECUTOR_REPORT_ENABLED` on, the seeded
offline executor gets its own `EXECUTOR_UNREACHABLE_BY_MINER` result at score 0 (`tests/cycle/test_cycle_unreachable_executor.py`);
a pod whose image defaults to a bare shell (`CMD ["/bin/bash"]`) stays up and opens to the renter, and the cycle's rented
pod SSH probe reads a banner from a live pod and none once its container is stopped (`tests/rental/test_rental_pod_runtime.py`).

**`tests/recreate`** — a recreate that keeps the pod's container layer, with the validator killed at each step. Not in the
default suites: it needs a machine with Sysbox, so `.github/workflows/pod-layer-swap.yml` runs it in KVM guests.

## Known verdicts the suite pins

- **No GPU → `SCRAPE_FAILED_ON_HOST`, not `GPU_COUNT_ZERO`.** The stack's executor has no `libnvidia-ml`, so
  `miner_jobs/machine_scrape.py` returns an empty GPU list and then derives its output key from `gpu_details[0]`;
  the validator sees the scrape's `IndexError` and the provider gets the generic "the scrape exited with an error" remediation. The suite asserts
  the current behaviour so a change to it is a visible diff (and the misleading remediation is tracked as a ticket).

## What it cannot prove (and where that is proven)

Weights on chain, the AVAILABLE verdict of an unrented executor behind `SysboxRequiredCheck` (needs sysbox on
bare metal), TDX/CVM attestation, the real GPU checks (matmul, VerifyX, nvml digest, fingerprint — `E2E_GPU=1` on a
GPU host is meant to run them; no such run yet), the portal → central-miner sync (the executor row is seeded),
Watchtower. Those stay on the team's staging (testnet-37, the staging A4000).
