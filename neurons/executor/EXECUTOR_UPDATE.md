# Executor updates

The standard stack (`docker-compose.yml` in this directory) updates itself. This page says how that works, how to make sure that a node is current, and what to run on a node that stopped updating.

## How a node updates itself

The stack runs two containers: `executor-executor-runner-1` and `executor-watchtower-1`.

1. At start, and then every 5 minutes, the updater (`executor-watchtower-1`, image `daturaai/lium-watchtower`, source `../../watchtower`) reads the digest of the current runner image from `https://lium.io/api/watchtower/digest`. A digest is the identity of an image: `sha256:` followed by 64 hex characters. The validator signs the response. The updater checks the signature.
2. When the runner container runs a different digest, the updater first makes sure that the host can start a GPU container: it starts a throwaway container from the runner's own image with every GPU requested and the entrypoint `true`, then removes it. The throwaway container carries the label `io.lium.watchtower.probe=nvidia-runtime`. Before the updater starts a new one, it removes every container with that label that an earlier check left behind, so a held host never collects them. If the daemon cannot start that container, the updater does not pull. It logs `Update held` with the reason and tries again at the next check. The most common reason is `NVIDIA_RUNTIME_MISMATCH`: the host's NVIDIA driver and its libraries no longer match, which happens after a driver package update without a reboot. A new executor container cannot start on such a host, so an update would take the node offline.
3. When the GPU container starts, the updater pulls `daturaai/compute-subnet-executor-runner@<digest>` and recreates the runner from it with the same name, labels, mounts and restart policy.
4. The runner starts the executor containers from the compose file that is baked into its image. That file pins the executor image by digest. When an executor container is already running, the runner first runs the same GPU check with the executor's current image. If it fails, the runner keeps the running executor, logs `Update held, running executor kept` with the cause and the remedy, and exits; it tries again when Docker restarts it. It pulls the new images first, then waits while a validator SSH session is open in the running executor (a pod create or a check; only the executor's own sessions count, not a login on the host or in a pod), because the recreate would cut it; a volume backup or restore is not waited for; it retries every 30 seconds and recreates anyway after 30 tries. Once the stack is up, the runner tags its own image as the host's `latest`, so a later `docker compose up -d` starts the same release and not the one from the day of the installation.

The updater never pulls by tag. A pull by tag (`runner:latest`) asks the host's Docker daemon, and the daemon asks a registry mirror first when `/etc/docker/daemon.json` has one. A mirror can keep an old copy of the tag, and the pull then "succeeds" with the old image. A pull by digest is content-addressed: the daemon checks the hash of what it receives, so a mirror can answer with the right image or with an error, never with an old one. When the daemon's path fails, the updater pulls the same digest from `registry-1.docker.io` directly, which the daemon's mirror setting does not cover.

Stacks started before this change run `nickfedor/watchtower` (or the older `containrrr/watchtower`), which pulls by tag. The runner replaces it: every time the runner starts, it checks the stack's updater container and, when it runs another image, starts `daturaai/lium-watchtower` in its place with the same name. When that container does not start, the runner puts the old updater back. The next runner release reaches those hosts through their old updater, so they need no step. The one-time restart below is for a host whose updater no longer runs.

## A node on an old executor image

The validator compares the executor image each node runs with the current release. The release just replaced still counts as current for 16 validation cycles (about 4 hours) after a push, so a node has time to update itself. After that:

- A free node on an old image fails validation, earns nothing and is off the rent list until it runs the current release.
- A rented node keeps its rental and its incentive. Update it before the rental ends, or it leaves the rent list then.

## Make sure that a node is current

Ask the node. The executor answers on the host port `EXTERNAL_PORT` from `.env`. Run this in the directory that holds `.env`:

```bash
curl -s "http://127.0.0.1:$(grep -E '^EXTERNAL_PORT=' .env | cut -d= -f2)/update-status" | python3 -m json.tool
```

`runner.running_digest` is the digest of the runner image the host runs. `runner.expected_digest` is the digest the validator signed. `runner.update_pending` is `true` when they differ, `false` when they match, and `null` when one of them is unknown (`runner.error` says which). `executor.running_digest` is the digest of the executor image itself. The validator compares that one to the current release.

Without the executor running, read the two digests by hand:

```bash
curl -s https://lium.io/api/watchtower/digest | python3 -c 'import sys, json; print(json.load(sys.stdin)["digest"])'
docker image inspect --format '{{index .RepoDigests 0}}' "$(docker inspect executor-executor-runner-1 --format '{{.Image}}')" | cut -d@ -f2
```

If the two digests are equal, the node runs the current runner. If they differ, the node is behind: follow the next section.

## Check the hotkey a node is set up for

The executor names the miner hotkey from `MINER_HOTKEY_SS58_ADDRESS` in `.env` on request. `nonce` is any 32 to 128 hex characters; the answer echoes it back:

```bash
curl -s "http://127.0.0.1:$(grep -E '^EXTERNAL_PORT=' .env | cut -d= -f2)/miner-identity?nonce=$(openssl rand -hex 16)"
```

The answer is `{"miner_hotkey": "<ss58>", "nonce": "<the nonce sent>"}`, plus `"account_claim"` when `MINER_ACCOUNT_CLAIM` is set in `.env` (`lium mine --register` writes it). An executor older than this route answers `401`: update it as described below.

## One-time restart of a node that stopped updating

If the node is behind, run this on the host. A `lium mine` installation puts the checkout at `compute-subnet` under the directory where `lium mine` was run, usually the home directory. For a manual installation, replace the first path with the directory that holds `neurons/executor/docker-compose.yml`:

```bash
cd ~/compute-subnet/neurons/executor && git pull && docker compose pull watchtower && docker compose up -d watchtower
```

What the command does:

1. `git pull` brings the current compose file with the digest-based updater. The checkout must be on the `main` branch: `git branch --show-current` prints `main`. If it prints another name, run `git checkout main` first.
2. `docker compose pull watchtower` fetches the updater image and nothing else. A pull of the runner tag would return the mirror's old copy again, so the command does not ask for it.
3. `docker compose up -d watchtower` replaces `nickfedor/watchtower` with the updater and does not touch the runner. The updater checks at start, pulls the current runner by digest and recreates the runner. The new runner then pulls the current executor image and recreates `executor-executor-1`.

Pod containers are not part of the compose project, so the command does not touch them. The executor container restarts once, the pods keep running.

A later `docker compose up -d` without a service name recreates the runner from the compose file too, because the runner's service definition changed. That is harmless: the updater brings the runner back to the signed digest at its next check.

If `git pull` stops because of local changes to tracked files, run `git stash && git pull && git stash pop`. Then run `docker compose pull watchtower && docker compose up -d watchtower`. If `git stash pop` reports a conflict, send the output to Lium support.

If the host has no runner at all (`docker compose ps -a executor-runner` lists nothing), the updater cannot make one for this stack. Create it without starting it:

```bash
docker compose create --no-recreate executor-runner
```

At its next check (within 5 minutes) the updater finds that container, verifies the signed digest, pulls the current runner by it and starts that in its place. The created container never runs: the updater does not probe with its image, and when the current runner fails to start it leaves the created one stopped (its log says `Switch to the new container failed`) and tries again at its next check. This needs `daturaai/lium-watchtower:1.2.3` or later, which the `git pull` above brings. If the runner then still shows `Created` and `docker logs executor-watchtower-1 --tail 5` says `Image is up to date`, the image on the host already is the signed one: `docker compose start executor-runner`.

After about two minutes (five after the `create` step), make sure that both containers are up:

```bash
docker compose ps -a executor-runner watchtower
```

The output must list `executor-executor-runner-1` and `executor-watchtower-1` with the state `Up`. A runner in the state `Created` is waiting for the updater's next check: look again after 5 minutes. Then run the `/update-status` command from the section above: `runner.update_pending` must be `false`. The node earns again at the next validation cycle after the executor image matches the current release.

## If `update_pending` stays `true` after the restart

Read the updater's log:

```bash
docker logs executor-watchtower-1 --tail 50
```

A line `Pull by digest failed through the daemon's registry path, retrying from Docker Hub directly` means the mirror could not serve the digest and the updater went to Docker Hub itself. The next lines say whether that worked. A line `Failed to fetch digest from endpoint` means the host cannot reach `lium.io`. Make sure that the outbound firewall allows `lium.io`. A line `Signature verification failed` means the clock is more than 10 minutes off, or the response did not come from the validator. Make sure that `date -u` is correct. A line `Runner container not identified this cycle, nothing pulled` means two containers carry the runner label. That happens for a moment during `docker compose up -d` and clears at the next check. If it stays, `docker ps -a --filter label=com.docker.compose.service=executor-runner` lists both. A container named `executor-executor-runner-1-previous-<id>` is the old runner of an update that was interrupted between its rename and its removal. The updater finishes that update on its own: a line `Starting the runner left behind by an interrupted update` means the runner under the real name was not running and was started; a line `Removing leftover runner container from an interrupted update` means the leftover was removed; a line `Restoring the name of a leftover runner container from an interrupted update` means the leftover was the only runner and got its name back. A line `Leftover runner container kept: the runner is not running` means the runner under the real name did not start (the line carries the error); the updater keeps both and goes on with the digest check. Then run `docker compose up -d`, which recreates the runner, and remove the leftover with `docker rm -f <name>`. A line `Update held: the NVIDIA runtime cannot start a GPU container on this host` means the host cannot start a GPU container right now, so the updater waits. The pods that already run on the host keep running; the hold exists so that they do. With `"reason_code": "NVIDIA_RUNTIME_MISMATCH"` the host's NVIDIA driver and its libraries do not match. The fix is a reboot, or a driver reload, and both stop every running pod. First click **Pause New Rentals** on the node in the Provider Portal: the node then takes no new rental, and the pod that runs now is not touched. Wait until the rental on this node ends. Then reboot the host or reload the driver, then run `docker compose up -d` here. The update runs at the next check after that. With `"reason_code": "RUNTIME_PROBE_FAILED"` the `error` field carries the daemon's message. To see the same failure by hand, start the probe the way the updater does, from the runner image that is already on the host: `docker run --rm --gpus all --entrypoint true "$(docker inspect executor-executor-runner-1 --format '{{.Image}}')"`. Do not use `ubuntu` or another image name here: a name is pulled from the registry, and a registry error then hides the runtime error. A line `Removing a stale runtime probe container` means an earlier check could not remove its throwaway container and this check removed it; nothing to do. A line `Update held` whose `error` starts with `stale runtime probe container not removed` means the daemon refuses to remove that container: `docker ps -a --filter label=io.lium.watchtower.probe` lists it, `docker rm -f <id>` removes it. If the log does not say, send the 50 lines to Lium support with the node address.

Do not restart the Docker daemon while the node has a rented pod. A daemon restart restarts every container on the host, pods included.
