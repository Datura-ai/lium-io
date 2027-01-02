# Validator

**[Validator Documentation](https://docs.lium.io/validators)**

Subnet 51 has one validator, operated by the Lium team (hotkey `5F7X5UpKSr26KU3jKfpLmT8kuKtBNyHhEnfS8xtxPCqCb13p`;
it swaps to `5F1aH9124FPvDNMWKgPCCJ8WeBBV3B3vpijDCyxZVyZgrEV9` — swap pending, executors and miners accept both).
This directory is its source. If you want to verify what the validator does, use the community
[sn51-auditor](https://github.com/Datura-ai/sn51-auditor) instead of running a second validator.
The steps below are for the Lium team's own deployments and for testnet.

## System Requirements

For validation, a validator machine will need:

- **CPU**: 4 cores
- **RAM**: 8 GB

Ensure that your machine meets these requirements before proceeding with the setup.

---

First, register and regen your bittensor wallet and validator hotkey onto the machine. 

For installation of btcli, check [this guide](https://github.com/opentensor/bittensor/blob/master/README.md#install-bittensor-sdk)
```
btcli s register --netuid 51
```
```
btcli w regen_coldkeypub
```
```
btcli w regen_hotkey
```

## Installation

### Using Docker

#### Step 1: Clone Git repo

```
git clone https://github.com/Datura-ai/lium-io.git
```

#### Step 2: Install Required Tools

```
cd lium-io && chmod +x scripts/install_validator_on_ubuntu.sh && ./scripts/install_validator_on_ubuntu.sh
```

Verify docker installation

```
docker --version
```
If did not correctly install, follow [this link](https://docs.docker.com/engine/install/)

#### Step 3: Setup ENV
```
cp neurons/validators/.env.template neurons/validators/.env
```

Replace with your information for `BITTENSOR_WALLET_NAME`, `BITTENSOR_WALLET_HOTKEY_NAME`, `HOST_WALLET_DIR`.
If you want you can use different port for `INTERNAL_PORT`, `EXTERNAL_PORT`.

`LOG_LEVEL` sets the validator's log level (default `INFO`). At `INFO`, an INFO check outcome that repeats the previous cycle is logged only at `DEBUG`, and only its step time stays at `INFO`; a repeated provider-state warning (such as missing collateral) is `DEBUG` too; other warnings, errors and the run's last or halting event (the one carrying the step summary) still log every cycle; set `LOG_LEVEL=DEBUG` and restart to see every outcome again. `DEBUG` makes the logs much larger, so use it for a short time.

#### Step 4: Docker Compose Up

```
cd neurons/validators && docker compose up -d
```

## How the port check samples declared ports

Each cycle the validator checks from outside that an executor's declared ports are forwarded. An executor needs at least `MIN_PORT_COUNT` (3) ports that answer to be listed.

Ports already held by a rental or a filler are skipped.

- **Which ports:** the lowest `BATCH_PORT_VERIFICATION_SIZE` (300) free declared ports: one `--network=host` batch container (two attempts), then the first 50 ports published in chunks of 10, then the first 10 one by one. A declaration of 300 ports or fewer is probed in full. The DinD probe then takes one port. **Declare only the ports you forward:** ports above the lowest 300 are never probed.
- **Per-range tally:** the port-connectivity event carries `port_ranges`, a list of `{range, declared, probed, answered}` entries. Declared ports are grouped into buckets of `PORT_RANGE_BUCKET_WIDTH` (5000) ports by external port, so a partial forward shows which part of a wide range answered.

Code: `src/services/executor_connectivity/port_selector.py` (`select`, `tally_port_ranges`) and `orchestrator.py`.

## Download speed from inside a container

The VerifyX speed test runs on the host network. A renter's container goes through the docker bridge and NAT and can get far less, so on an idle node (no pod, no filler) the validator also starts a throwaway `alpine:3.19` container (with `sysbox-runc` where the node has it) and reads up to 16 MiB of a pinned PyPI wheel (files.pythonhosted.org) and a pinned Hugging Face file, 30 s each. The same container then uploads a test file to Cloudflare's speed-test endpoint, the reference the host-side VerifyX test uses. Each run logs `CONTAINER_DOWNLOAD_SPEED` with endpoint (`pypi`, `hf`, `cf_up`), bytes, seconds and Mbps, or an error kind (`dns_failed`, `unreachable`, `timeout`, `connection_reset`, `http_error`, `no_output`, `other`).

A reading fails when every download is under `CONTAINER_DOWNLOAD_SPEED_MIN_MBPS` (10 Mbps) or a download cannot connect. With `CONTAINER_SPEED_FLEET_RULE_ENFORCED` on (the default), it also fails when one download is slow, or when the upload is under `CONTAINER_UPLOAD_SPEED_MIN_MBPS` (10 Mbps) or cannot connect, unless the endpoint is slow for other nodes too. Set the switch to false to judge the downloads alone. A clean pass is reused for a while; after a failing reading the next run measures again. A failing reading on the `lium-rentals` network that a later one confirms fails the node: `CONTAINER_DOWNLOAD_SLOW` (score 0, until a reading passes). A failing default-bridge reading is only logged as `CONTAINER_DOWNLOAD_SLOW_OBSERVED`. An endpoint the validator cannot reach either, an HTTP error or a container that did not start is no verdict.

The same container also reads the pod path over long distances, since a short burst to the nearby speed-test edge can pass while a renter's long transfers lose packets. While the downloads run, it pings `1.1.1.1` and `8.8.8.8` (50 packets each, 0.2 s apart). After them, when `CONTAINER_LONG_RTT_SINK` (`host:port` of a TCP discard sink, empty by default) is set, it sends one TCP flow to that sink for 10 s and takes the rate from the container's own sent-bytes counter over the last 8 s. Both go into the log line as `path` (each target's loss, and the flow's bytes, seconds and Mbps). The rented reading below runs the same read and stores it with its reading. Neither changes a verdict yet.

Code: `src/services/task/checks/container_download_speed.py`.

A rented node gets the same downloads plus a disk write, from a throwaway container beside the renter's pod, once every `RENTED_THROUGHPUT_INTERVAL_HOURS` (3). The container writes 256 MiB with fsync (O_DIRECT where the filesystem takes it) and reads the two pinned files. Each run logs `RENTED_THROUGHPUT`. A reading fails when the downloads fail the test above, or the write runs under `RENTED_THROUGHPUT_DISK_MIN_MB_PER_S` (50). The renter's own traffic is not an excuse below those floors. When the 2 s before the probe already moved `RENTED_THROUGHPUT_BUSY_MBPS` (200) in either direction on the host's network cards or `RENTED_THROUGHPUT_DISK_BUSY_MB_PER_S` (200) on a disk under the docker root, a slow side is inconclusive (see below), since the host can make that load itself. A slow side is also inconclusive when the host's network counters cannot be read, when the disk under the docker root cannot be identified, or when the download fell back to the default bridge instead of `lium-rentals`. A download container that never reports and a disk write that fails or reports nothing are inconclusive too. Only an HTTP error or an endpoint the validator cannot reach either stays no verdict without a limit, since neither is the node's doing. When, while the probe measured a failing side, the rented pods themselves moved 5 Mbps on their own network interfaces, or 2 MB/s or 20 requests/s in their own container cgroup, that is renter load. Only the pods' own counters count, so traffic the host makes outside the pods cannot excuse a slow node. The validator also checks every process in the pod's cgroup and network namespace. If all of them belong to the container (started by its init), the side is no verdict, however often it happens: a renter keeping the disk or link busy is never slow. If a process from outside the container was attached there, the pod's load does not count and the side fails. If the processes cannot be read, the side is inconclusive. A failing side is also inconclusive when any rented pod's counters cannot be read at both the start and the end of that side (the pod stopped, restarted or was never readable). Inconclusive means no strike and no pass, however many in a row, and the node is measured again 30 min later: load that cannot be attributed never fails a node. Two failing readings among one side's last three set the score to 0 (`RENTED_THROUGHPUT_SLOW`), even with a pass between them, until that side passes a reading. A side that failed is read again 30 min later. Its message names the failed side (network, with the source, or disk) and the measured value against the required one. A due reading is skipped when the earlier checks left too little of the cycle; three such skips in a row set the score to 0 (`RENTED_THROUGHPUT_NOT_RUN`) until a reading completes. The rental keeps running.

Every cycle, also one that a failed check ends, the validator sends the node's last slow container download and upload, idle or rented, as `container_download_mbps` and `container_upload_mbps` in the specs, for the backend to cap the listed speeds. When the 16 MiB Hugging Face download took 2 s or more, the same file is read again for up to 10 s over 4 connections (256 MiB at most), and that speed is the one sent. Each is null when the last usable reading was not slow, or is older than 7 days. The upload is one short transfer, so the faster of the last two is judged and sent, and null while there is only one. An upload that did not finish counts as the most it could have run at. A reading without a finished download, or a slow rented one taken while something else used the link, is not usable and leaves the last one standing.

Code: `src/services/task/checks/rented_throughput.py`.
