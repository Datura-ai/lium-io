# Executor

**[Node Quickstart on docs.lium.io](https://docs.lium.io/providers/nodes/quickstart)**

## Quick setup with `lium mine` (recommended)

Before the first command, the machine needs:

- **Ubuntu 22.04, 24.04 or 26.04 on x86_64**, kernel 5.19 or newer (6.x recommended; `hostnamectl` shows both), and root or passwordless `sudo`;
- **the NVIDIA driver loaded** — `nvidia-smi` lists the GPUs;
- **Docker Engine installed and running** — `docker ps` works. The Sysbox installer below refuses to run without it (`lium mine` runs the Docker install script too, but only after this step, and it is a no-op on a machine that already has Docker);
- **a public IP** with the service port (`8080`) and the node SSH port (`2200`) reachable, and the hotkey (SS58 address) of your registered provider account — see the [Provider Quickstart](https://docs.lium.io/providers/quickstart).

**GB200 and GB300 (Grace, ARM) hosts:** the executor image is built for arm64 as well, and validators verify aarch64 nodes with their ARM build. A GB200 or GB300 NVL72 compute tray is a 4-GPU host: turn on GPU splitting with a minimum of 1 for idle pay.

RAM, disk (including the 1.5× VRAM rule for the idle incentive) and the recommended XFS storage setup are in the [Node Quickstart requirements](https://docs.lium.io/providers/nodes/quickstart#requirements).

Install [Sysbox](https://docs.lium.io/providers/nodes/sysbox) first — validators reject a node without the `sysbox-runc` runtime. The installer below also sets up the NVIDIA Container Toolkit:

```shell
curl -fsSL https://raw.githubusercontent.com/Datura-ai/lium-io/main/neurons/executor/nvidia_docker_sysbox_setup.sh | sudo bash
```

The installer also sets up size-limited volumes, see [Volume plugin (vloopback)](#volume-plugin-vloopback). It exits `1` when this host cannot mount one.

Then run the node in one command, with your provider hotkey:

```shell
curl -fsSL https://lium.io/mine.sh | bash -s -- -k <your_provider_hotkey_ss58>
```

The script installs the [`lium`](https://github.com/Datura-ai/lium) CLI and runs `lium mine`, which:

1. clones this repository into `./compute-subnet` (or pulls the branch if the directory already exists),
2. runs `scripts/install_executor_on_ubuntu.sh` (Docker Engine and the compose plugin), then checks prerequisites — `nvidia-smi`, `nvidia-container-cli`, `docker info`,
3. renders `neurons/executor/.env` from `.env.template` with the hotkey and the ports — you are prompted for the service port (`8080`), the node SSH port (`2200`), an optional public SSH port and an optional renting port range; pass `--auto` to accept the defaults without prompts,
4. starts the executor with `docker compose up -d` and waits for the node API to answer,
5. runs the validator's own check against the node (`daturaai/compute-subnet-validator:preflight`).

At the end it prints the node's endpoint, GPU type and count, and a `provider.lium.io/nodes?action=add&…` link that pre-fills the **Add Node** form in the [Provider Portal](https://provider.lium.io) with those values. Other options: `-d/--dir` (checkout directory, default `compute-subnet`) and `-b/--branch` (default `main`); `lium mine --help` lists them.

## Manual setup

Use this path if you want to set every value yourself instead of running `lium mine`.

### Requirements
* Ubuntu machine
* install [docker](https://docs.docker.com/engine/install/ubuntu/)


### Step 1: Clone project

```
git clone https://github.com/Datura-ai/lium-io.git
```

### Step 2: Install Required Tools

Run following command to install required tools: 
```shell
cd lium-io && chmod +x scripts/install_executor_on_ubuntu.sh && scripts/install_executor_on_ubuntu.sh
```

It installs Docker if missing. If Docker is already installed, it starts the daemon, adds your user to the `docker` group and installs the compose plugin if absent. A permission error on the Docker socket means your session does not have the group yet: run `newgrp docker` (or log in again) and rerun. If sudo needs a password, the script asks for it once at a terminal; without a terminal (for example a provisioning tool), run `sudo -v` first.

if you don't have sudo on your machine, run
```shell
sed -i 's/sudo //g' scripts/install_executor_on_ubuntu.sh
```
to remove sudo from the setup script commands

### Step 3: Configure Docker for Nvidia

Please follow [this](https://stackoverflow.com/questions/72932940/failed-to-initialize-nvml-unknown-error-in-docker-after-few-hours) to setup docker for nvidia properly 


### Step 4: Install and Run

* Go to executor root
```shell
cd neurons/executor
```

* Add .env in the project
```shell
cp .env.template .env
```

* Install Sysbox and the NVIDIA Container Toolkit (root is required)
```shell
sudo ./nvidia_docker_sysbox_setup.sh
```

Put your provider hotkey (SS58 address) in `MINER_HOTKEY_SS58_ADDRESS` — the variable keeps its historical name.
You can change the ports for `INTERNAL_PORT`, `EXTERNAL_PORT`, `SSH_PORT` based on your need; the template's
defaults are `8001` / `8001` / `2200` (`lium mine` proposes `8080` for the service port instead).

- **INTERNAL_PORT**: internal port of your executor docker container
- **EXTERNAL_PORT**: external expose port of your executor docker container
- **SSH_PORT**: ssh port map into 22 of your executor docker container. Inbound SSH must reach it directly, not through a relay, tunnel or Docker's userland-proxy: the validator's keys log in only from the validator's addresses.
- **EXECUTOR_SSH_SOURCE_PIN**: [Optional] On by default: once Lium turns the pin on, the validator's keys log in only from the validator's addresses. Set to `false` only if inbound SSH to your executor passes through a relay or tunnel, or through Docker's userland-proxy (sshd then sees the Docker gateway address).
- **SSH_PUBLIC_PORT**: [Optional] ssh public access port of your executor docker container. If `SSH_PUBLIC_PORT` is equal to `SSH_PORT` then you don't have to specify this port.
- **EXECUTOR_SSH_SOURCE_LIMITS**: [Optional] On by default. sshd lets one address hold at most 10 unfinished logins and refuses an address for a while after repeated failed logins, so one scanner cannot crowd out the validator. The validator's addresses and private addresses are never refused. They turn off by themselves in a CVM and on the first connection from a private address (a relay, tunnel or NAT in front of port 2200, or Docker's userland-proxy then shows one address for every client); set `false` to turn them off from the start. `.env` is read when the container is created: apply a change with `docker compose up -d --force-recreate`: the `.env` is mounted into the runner, so a plain `docker compose up -d` or `docker restart` keeps the old values.
- **MINER_HOTKEY_SS58_ADDRESS**: your provider hotkey (SS58 address). It must be the hotkey this node is listed under: the validator signs each SSH key it sends for the miner hotkey it is validating, and the executor logs (and, once enforcement is on, refuses) a key issued for a different hotkey
- **RENTING_PORT_RANGE**: The port range that are publicly accessible. This can be empty if all ports are open. Available formats are: 
  - Range Specification(`from-to`): a range of ports, such as 2000-2005. This means ports from 2000 to 2005 will be open for the validator to select.
  - Specific Ports(`port1,port2,port3`): individual ports, such as 2000,2001,2002. This means only ports 2000, 2001, and 2002 will be available for the validator.
  - Default Behavior: If no ports are specified, the validator will assume that all ports on the executor are available.
- **RENTING_PORT_MAPPINGS**: Internal, external port mappings. Use this env when you are using proxy in front of your executors and the internal port and external port can't be the same. You can ignore this env, if all ports are open or the internal and external ports are the same. example:
  - if internal port 46681 is mapped to 56681 external port and internal port 46682 is mapped to 56682 external port, then RENTING_PORT_MAPPINGS="[[46681, 56681], [46682, 56682]]"

Note: Please use either **RENTING_PORT_RANGE** or **RENTING_PORT_MAPPINGS** and DO NOT use both of them if you have specific ports are available.

Optional, commented out in the template (`src/core/config.py` has the defaults):

- **COMPUTE_REST_API_URL**: the Lium backend the executor pre-pulls its GPU's cache template image from (default `https://lium.io/api`; empty disables the pre-pull)
- **PRE_PULL_TEMPLATES_ENABLED**: on an idle node, also pull the most-rented official template images so rentals start faster; this uses disk (keeps `PRE_PULL_MIN_FREE_GB` free) and bandwidth (default `true`; set `false` to opt this node out)
- **CACHE_TEMPLATE_REFRESH_SECONDS**: how often the template digest is re-checked (default `900`)
- **CONTAINER_SIGNATURE_MAX_AGE_SECONDS**: maximum clock skew accepted on signed pod-metrics and pod-log requests (default `300`; keep the host on NTP rather than widening this)
- **LOCAL_VERIFY_MAX_DEADLINE_SECONDS**: the executor answers the validator's one-call `POST /verify` (the verification suite from one signed intent, posted through the validator's SSH connection to the executor's loopback port; a request from the network is refused, and so is an intent that names neither this host's `MINER_HOTKEY_SS58_ADDRESS` nor `LIUM_POOL_HOTKEY`); this is the longest a `/verify` intent may keep the GPU before the executor answers with what finished (default `600`)
- **LOCAL_VERIFY_INTENT_WINDOW_SECONDS**: how far a `/verify` intent's `issued_at` may be from this host's clock (default `120`; NTP, as above)
- **REQUIRE_MINER_BOUND_SSH_KEY**: refuse a validator SSH key that was not signed for this host's `MINER_HOTKEY_SS58_ADDRESS` or `LIUM_POOL_HOTKEY` (default `false`: such a key is accepted and logged as `ssh_key_miner_binding`)
- **LIUM_POOL_HOTKEY**: the Lium pool hotkey, also accepted for validator SSH keys and `/verify` intents because a provider on Lium-held (USDT) payouts is served under it (default: the Lium pool hotkey; empty accepts only `MINER_HOTKEY_SS58_ADDRESS`). Written at start to `/etc/liumd/pool_hotkey` for liumd. A TEE (dstack) node cannot set it and always uses the default
- **NODE_HEARTBEAT_ENABLED**: send a signed heartbeat to `{COMPUTE_REST_API_URL}/v1/node-heartbeat` every interval, signed with this host's SSH ed25519 host key, so the backend sees uptime between validator checks (default `false`; a failed send is logged and retried, and repeated 401/404 answers back off up to one hour). A new container makes a new host key at start, so the backend refuses its heartbeats until the next validator check has connected to the node and passed on the new key
- **NODE_HEARTBEAT_INTERVAL_SECONDS**: seconds between heartbeats (default `60`; a value below `10` is used as `10` with a warning)
- **TELEMETRY_REPORTS_ENABLED**: send CPU, memory, disk, network and GPU readings of this host every 30 seconds to `/v1/liumd-reports` on the host of `COMPUTE_REST_API_URL`, signed with this host's SSH ed25519 host key (default `true`). They also hold the name, state, start or stop time and exit code of `pod_*` and `filler_*` containers, but no other container, process or file names. After a network error or a temporary refusal (408, 429, 5xx) the same report is sent again every 5 seconds for up to 25 seconds, and repeated 401/404 answers back off up to two minutes. A TEE (dstack) node cannot set it and always uses the default


* Run project
```shell
docker compose up -d
```

The stack then updates itself. How that works, how to make sure that a node is current, and the one-time restart for a node that stopped updating: [EXECUTOR_UPDATE.md](EXECUTOR_UPDATE.md).

## Recommended Setup For GPUs and Docker

### Step 1: Ensure `nvidia-container-toolkit` is installed. 

```shell
nvidia-container-cli --version
```

### Step 2: Ensure you installed latest `nvidia-container-cli` version. 
You can find latest version in [NVIDIA Container Toolkit Github Repository](https://github.com/NVIDIA/libnvidia-container). 

You can upgrade your `nvidia-container-toolkit` with following command:

```shell
sudo apt-get update && sudo apt-get install --only-upgrade nvidia-container-toolkit
```

### Step 3: Enable cgroups for docker. 

Go to `/etc/nvidia-container-runtime/config.toml` and enable `no-cgroups=false`. 

### Step 4: Update docker daemon.json file. 

Go to `/etc/docker/daemon.json` and add `"exec-opts": ["native.cgroupdriver=cgroupfs"]`. 

```json
{
    "runtimes": {
        "nvidia": {
            "path": "nvidia-container-runtime",
            "runtimeArgs": []
        }
    },
    "exec-opts": ["native.cgroupdriver=cgroupfs"]
}
```

### Step 5: Sysbox setup

#### System Requirments
| OS          | Version |
|-------------|---------|
| Ubuntu      | 22.04+  |
| Kernel      | 5.19+ (6.x recommended) |

Why 5.19: overlayfs on ID-mapped mounts, which Sysbox needs for GPUs, landed in 5.19; `nvidia_docker_sysbox_setup.sh` checks it.

Checking OS and Kernel version
```shell
hostnamectl
```

Get the HWE kernel on Ubuntu 22.04 if the kernel version is older than 5.19
```shell
sudo apt update
sudo apt install --install-recommends linux-generic-hwe-22.04
sudo reboot
```
On NVIDIA's own kernel (`uname -r` ends in `-nvidia`, as on DGX OS 6) install `linux-nvidia-hwe-22.04` instead. The setup script below prints the right command, including the driver's modules where they came prebuilt.

Installation of sysbox (as root; `sudo ./nvidia_docker_sysbox_setup.sh --check` only runs the host checks)
```shell
sudo ./nvidia_docker_sysbox_setup.sh
```

The installer also gives `sysbox-fs` and `sysbox-mgr` 90 s to start and restarts them on failure (`/etc/systemd/system/<service>.service.d/lium-restart.conf`), so a slow boot no longer leaves Sysbox down. On a node set up before this, run the installer again; adding these files restarts no service. If Sysbox is down after a reboot, run `sudo systemctl restart sysbox`.

The installer also installs `lium-sysbox-layer-reset.service`: after a power loss or hard reset it gives each pod's files back to the pod before Docker starts, so sudo and apt keep working inside rented pods. Validators will install it on Sysbox nodes that lack it or run an older one, while no pod is rented on them (not released yet); to install it now, run `sudo ./nvidia_docker_sysbox_setup.sh --install-layer-reset`. It only writes the unit and a Docker drop-in: it runs no reset and restarts nothing, so running pods are not touched. It needs `/usr/bin/python3` on the host. Docker starts after the reset whether it worked or not, and a reset gets 15 minutes at most, so it never keeps Docker or the executor down. If Docker's data-root is not `/var/lib/docker`, the same step links `/var/lib/docker/containers` to `<data-root>/containers`: without it a quick restart of a pod can delete its inner Docker, k3s and BuildKit data. A `/var/lib/docker/containers` folder with old containers in it is left as it is and the step answers `layer_reset_failed containers-link`; move the folder away and run the step again. To move Docker's data-root, see the steps below. To take the service out, run `sudo ./nvidia_docker_sysbox_setup.sh --remove-layer-reset`: it disables and removes the unit and Docker's drop-in, leaves the containers link in place, and restarts nothing. On the next boot, the reset retries. It resumes from its saved position only if the container has not started since and the saved position still matches; otherwise it walks that pod's files again from the start. If one was cut off while it restored a file's setuid bit or capability, removal answers `layer_reset_failed recovery_needed` and keeps the program, with the unit disabled: stop Docker, run `sudo python3 -I /usr/local/sbin/lium-sysbox-layer-reset --replay-only` to restore them, start Docker, then run the removal again.

**Moving Docker's data-root:** do it while no pod is rented. Do not do it while `docker plugin ls` shows a `vloopback` plugin, ask support first: the plugin keeps the disks of rentals under the old path, and a pod with such a disk does not start after the move. The steps below also keep a pod that is still on the node. Sysbox remembers each pod's old folder until it is restarted: without that step the pod does not start again after its next stop.
```shell
new=/data/docker   # the new folder
running=$(docker ps -q)
docker stop $running
docker ps   # must list nothing: with live-restore a container runs on while Docker is stopped
sudo systemctl stop docker.socket docker
sudo systemctl restart sysbox
# back to /var/lib/docker: first remove the link /var/lib/docker/containers
# copy the folder, rename the old one, set the new "data-root" in /etc/docker/daemon.json
# the containers link before Docker starts, so that no container can start on the old folder:
[ "$new" = /var/lib/docker ] || { sudo mkdir -p /var/lib/docker && sudo ln -sfT "$new/containers" /var/lib/docker/containers; }
# if this line starts nothing, the link is not right: rename the old folder and go back to the line above
sudo test /var/lib/docker/containers -ef "$new/containers" && sudo systemctl start docker
sudo ./nvidia_docker_sysbox_setup.sh --install-layer-reset   # writes the new folder into the boot reset
docker start $running
```

Verify sysbox is working correctly with gpu
```shell
docker run --rm --runtime=sysbox-runc --gpus all daturaai/compute-subnet-executor:latest nvidia-smi
```

The above command should show the `nvidia-smi` result if sysbox is installed correctly.


### Step 6: Restart docker. 

```shell
sudo systemctl restart docker
```

### Volume plugin (vloopback)

A rental with a disk limit gets its volume from the `vloopback` Docker volume plugin ([`ashald/docker-volume-loopback`](https://github.com/ashald/docker-volume-loopback)), mounted into the pod's Sysbox container. Once Sysbox runs a GPU container, `nvidia_docker_sysbox_setup.sh` does this itself, and re-running it on a working host changes nothing.

If Docker cannot limit a container's disk (it needs overlay2 on xfs mounted with pquota, not the containerd image store), one renter can fill the disk and take the node down. The installer and `--check` then skip all three steps below, count it as a `FIX` and point to `sudo "$HOME/.local/bin/lium" gpu-splitting setup --device <spare disk>` ([Docker Storage Setup](https://docs.lium.io/providers/nodes/docker-storage)).

Otherwise the installer:

1. installs the plugin when it is missing, with `DATA_DIR=<Docker data-root>/loopback` (the data-root is `docker info --format '{{.DockerRootDir}}'`). It installs by digest `ashald/docker-volume-loopback@sha256:caafc80c60c3630812433c6e5ebb4df5ca514333cbec4af6a3a5164c150fd170`, the plugin the validators' rental path installs today;
2. on a plugin whose `DATA_DIR` is not an absolute path, stops if a rental is running, then sets `DATA_DIR=<Docker data-root>/loopback` and enables the plugin;
3. creates a 1 GB test volume, checks that `docker volume inspect` shows a `Mountpoint` starting with `/`, mounts the volume into a Sysbox container (`daturaai/compute-subnet-executor:latest`), writes a file and reads it back, lets the container exit (which unmounts the volume) and removes the container and the volume.

On an ARM64 (aarch64) host the installer and `--check` skip all three steps: that plugin is built for x86 only. The validator installs the ARM64 build of the newer `vloopback:v3` plugin itself, at the first rental with a disk limit.

The install has 300 seconds, the test container 120 and every other Docker command 30. When a step fails, the installer prints one message with the cause and this link, restarts the executor it stopped, and exits `1`; an interrupted run removes its test container and volume on exit. `--check` runs step 3 on an installed plugin and prints `FIX` lines for steps 1 and 2 without changing the plugin.

The same commands by hand:

```shell
root=$(docker info --format '{{.DockerRootDir}}')
docker plugin install ashald/docker-volume-loopback@sha256:caafc80c60c3630812433c6e5ebb4df5ca514333cbec4af6a3a5164c150fd170 --alias vloopback --grant-all-permissions DATA_DIR=$root/loopback   # when the plugin is missing
docker plugin disable vloopback && docker plugin set vloopback DATA_DIR=$root/loopback && docker plugin enable vloopback   # when DATA_DIR is not absolute; stop rentals first
```

For the mount test (step 3), run `sudo bash nvidia_docker_sysbox_setup.sh --check`. It uses a test volume with its own name and removes only that one. Do not test with a volume you create by hand: `docker volume create` reuses an existing volume of the same name, and removing it afterwards deletes that volume's data.

Causes the installer names:

- **`docker plugin disable` fails with `plugin vloopback:latest is in use`**: the installer has to disable the plugin to change its `DATA_DIR`, and Docker refuses while any volume made with the plugin exists. Do not remove any of those volumes, even one no container uses: when a rental is stopped (for example on a low balance) its container is removed but its `volume_*` disk is kept for the renter, and removing it deletes the renter's data for good. Restarting Docker does not help either, since Docker counts each volume as a use of its plugin again on start. Leave the plugin and the volumes as they are and send support the installer output and the output of `docker plugin inspect vloopback` and `docker volume ls` (the driver shows as `vloopback` or `vloopback:latest`).
- **`error setting up ID-mapped mount on path 206/fs` (a relative path, any number before `/fs`) from the volume test**: that path is an image layer, not the volume. Sysbox 0.6.6 and older fail this way on a large image with Docker's containerd image store; see [Sysbox troubleshooting](https://docs.lium.io/providers/nodes/sysbox). Re-run the installer with no rental on the node (it upgrades an older Sysbox). If `sysbox-runc --version` already shows the version the installer pins, send support the installer output and the output of `sysbox-runc --version` and `docker plugin inspect vloopback` before changing the plugin.
- **`setting up ID-mapped mount on path l/<ID>` when a rental starts**: the renter's image has more layers than fit in one page of overlay mount options (no fixed count: the longer Docker's data-root path, the fewer layers fit), and Sysbox 0.7.1 cannot start such an image on Docker's classic `overlay2` image store, nor Sysbox 0.6.6 and older on Docker's containerd image store (where the path reads `<n>/fs`) ([nestybox/sysbox#725](https://github.com/nestybox/sysbox/issues/725); fixed upstream but not in a Sysbox release yet). On the containerd store the copy below is made only on Docker 29.8.0 or newer and when one containerd runs, reads `/etc/containerd/config.toml` (no `--root`, no other `--config`, no snapshotter `root_path`, no proxy snapshotter, the file not a symlink), uses the `overlayfs` snapshotter and keeps its root, snapshots and content store (including their `snapshots`, `ingest` and `blobs` folders) on the same disk as Docker's data-root; re-running the installer with no rental upgrades Sysbox and removes the cause. A node whose `docker info` shows the containerd image store (`driver-type io.containerd.snapshotter.v1`) and whose `sysbox-runc --version` is 0.7.0 or newer starts such an image as is, so the validator keeps no disk for a copy there; when either cannot be read, it keeps the room as below. When the rental takes the whole node's disk, the validator then builds a single-layer copy of the image on your node (`lium-flattened:<image ID>`, about the image's size on Docker's disk, reused by later rentals of the same image) and starts the pod from it; when the copy would leave less than 10 GB free beyond the disk the pod was granted, the renter is told to pick another node. Any other rental (for example one that shares the node with other rentals) gets no copy: it fails with this error and the renter is told to rent another node or flatten the image into fewer layers. No change is needed on your side.
- **`error setting up ID-mapped mount on path /…` (an absolute path) from the volume test**: Sysbox mounts volumes through ID-mapped mounts, and the filesystem under Docker's data-root does not support them. Put the data-root on ext4 or XFS ([Docker Storage Setup](https://docs.lium.io/providers/nodes/docker-storage)), then run the installer again.
- **`docker plugin install` fails**: the host cannot pull `ashald/docker-volume-loopback` from Docker Hub. Check the host's proxy or DNS, then run the installer again.

Validator releases after this change also run the test in the machine scrape, on nodes whose Docker accepts `--storage-opt` (a node without it is rented without a container disk limit and is not tested); a validator on an earlier release does not run it. The scrape checks the plugin, `Mountpoint`, and a volume mounted into a container under the runtime this node's rentals get (Sysbox when the scrape's Sysbox GPU test passes, Docker's default runtime otherwise). They only read the plugin, never install or change it, and remove their test container and volume (`lium_storage_check_*`) when the test ends.

### Docker data-root on a loop image

A data-root on a loop-mounted image file (`/dev/loopN` in `df /var/lib/docker`) must have direct I/O on. Buffered, every write in a rented pod is cached twice; one pod writing heavily can stall Docker for minutes and the node is delisted. The installer reports it as a `FIX`. Better: put the data-root on a real disk ([Docker Storage Setup](https://docs.lium.io/providers/nodes/docker-storage)).

**Switch it on now** (no rental running; on a busy device the command waits until the writes stop):

```shell
sudo losetup --direct-io=on /dev/loopN
losetup -l -O NAME,BACK-FILE,DIO   # DIO is 1
```

**Keep it across reboots.** `mount -o loop` cannot set direct I/O, so a unit sets it after the mount, and Docker requires that unit. While Docker's data-root (`"data-root"` in `/etc/docker/daemon.json`, else `/var/lib/docker`) is on the image and the image does not mount, Docker stays stopped instead of starting on the empty directory. When direct I/O cannot be set (`losetup` fails with `Invalid argument`, e.g. an image whose sector size is smaller than its disk's), Docker still starts so the node stays up, the journal shows a warning and the installer's `--check` reports `FIX`; move the data-root to a real disk then. Once the data-root is elsewhere (moved by hand, by `lium mine` or by `lium gpu-splitting setup`), or a real disk replaces the image at the same mount point, the unit does nothing and Docker starts. The example uses the image `/data/img.raw` mounted at `/data/dockerimg`.

1. In your existing `/etc/fstab` line for the image, add `nofail,x-systemd.requires=/data`. Keep its filesystem type and its quota option (`pquota` / `prjquota`): Docker's `--storage-opt` needs them. Name the disk under `/data` by `UUID=`: a `/dev/nvmeX` name can change on reboot.

   ```
   /data/img.raw /data/dockerimg xfs loop,pquota,nofail,x-systemd.requires=/data 0 0
   ```

2. The script, the unit, and Docker requiring it:

   ```shell
   sudo tee /usr/local/sbin/loop-dio-docker >/dev/null <<'EOF'
   #!/bin/sh
   MNT=/data/dockerimg
   root=$(tr -d '\n\r' 2>/dev/null </etc/docker/daemon.json | sed -n 's/.*"data-root"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p')
   root=${root:-/var/lib/docker}   # no "data-root" key: Docker's default
   case "$root" in "$MNT" | "$MNT"/*) ;; *) exit 0 ;; esac   # data-root not on the image: nothing to do
   src=$(findmnt -n -o SOURCE --mountpoint "$MNT") || { echo "$MNT is not mounted, Docker stays stopped"; exit 1; }
   case "$src" in /dev/loop*) losetup --direct-io=on "$src" || echo "<4>direct I/O failed on $src, Docker starts buffered: move the data-root to a real disk" ;; esac   # a real disk needs nothing
   EOF
   sudo chmod 755 /usr/local/sbin/loop-dio-docker
   sudo tee /etc/systemd/system/loop-dio-docker.service >/dev/null <<'EOF'
   [Unit]
   Description=Direct I/O on the Docker data-root loop device
   Wants=data-dockerimg.mount
   After=data-dockerimg.mount
   Before=docker.service containerd.service
   [Service]
   Type=oneshot
   RemainAfterExit=yes
   ExecStart=/usr/local/sbin/loop-dio-docker
   [Install]
   WantedBy=multi-user.target
   EOF
   sudo mkdir -p /etc/systemd/system/docker.service.d
   printf '[Unit]\nRequires=loop-dio-docker.service\nAfter=loop-dio-docker.service\n' | sudo tee /etc/systemd/system/docker.service.d/loop-dio.conf >/dev/null
   sudo systemctl daemon-reload && sudo systemctl enable loop-dio-docker.service
   ```

   `data-dockerimg.mount` is the mount unit systemd makes from the fstab line; for another mount point, `systemd-escape -p --suffix=mount <dir>` prints its name.

### Backups and DNS

The executor checks the backup repository (before a backup and before a restore) from inside its own container, which resolves names through Docker's resolver for the compose network (`127.0.0.11`). When that resolver fails (`lookup ... on 127.0.0.11:53: server misbehaving`), the executor repeats the check in a helper container on Docker's default bridge, the same network the backup itself runs on. If backups still fail with that error, fix the host's upstream DNS in `/etc/resolv.conf` (or `dns` in `/etc/docker/daemon.json`) and restart Docker. Nodes get this through the normal automatic update; nothing to re-pull.

## The executor image

`Dockerfile` starts from `python:3.11-slim` pinned by digest; the comment above the `FROM` line names the tag and the date the digest was taken. To move to a newer base, resolve the tag (`docker buildx imagetools inspect python:3.11-slim`), put the new digest on that line and rebuild. The build ends with `sshd_setup.sh`: its drop-in `/etc/ssh/sshd_config.d/lium.conf` sets `LoginGraceTime 20` and `MaxStartups 60:30:200` and, when the base's OpenSSH knows `PerSourcePenalties` (9.8 and later), `PerSourceMaxStartups 10`, `PerSourcePenalties yes` and a `PerSourcePenaltyExemptList` of the private ranges and the image's validator SSH sources; it fails the build when `sshd -T` rejects the rendered configuration. At start `run.sh` calls `sshd_setup.sh start`, which puts the build's off drop-in (`PerSourceMaxStartups none`, `PerSourcePenalties no`) in front of `lium.conf` when `EXECUTOR_SSH_SOURCE_LIMITS=false` or the executor runs in a CVM, where every client reaches sshd from one address; `sshd_log_receiver.py` does the same and reloads sshd on the first connection from a private address (sshd's `Connection from` line, before authentication). The same drop-in sets `LogLevel VERBOSE`, so every login records the key fingerprint that opened it. The container runs no syslog: `run.sh` starts `sshd_log_receiver.py` as `/dev/log`, which keeps the `Accepted` lines with sshd's time and pid in `/var/log/sshd-auth.log` (renamed to `.1` past 50 MB). Each cycle the validator logs the lines it has not read yet as `Executor sshd logins` and moves its cursor in `/var/log/sshd-auth.cursor` only after that.

Backups and restores keep running when the executor container is restarted or updated. The executor only resolves the workspace and starts the operation's `lium-storage-…` helper container. Inside the helper, `src/storage_runner.py` runs restic, retries and reports progress, so a release never interrupts an operation. Cancelling an operation still stops it.

### Validator hotkeys and uploaded ssh keys

The executor accepts a request signed by the validator hotkey only. The hotkey is compiled into the image (`src/core/config.py`, `VALIDATOR_HOTKEY_SS58`, overridable at build time with `VALIDATOR_HOTKEY_SS58=<ss58> bash docker_build.sh`). During a hotkey rotation the image accepts a second one, `VALIDATOR_NEXT_HOTKEY_SS58` (same file, or `VALIDATOR_HOTKEY_SS58=<ss58> VALIDATOR_NEXT_HOTKEY_SS58=<ss58>` at build time; `docker_build.sh` refuses `next` without `current`), and a signature by either is valid; with it empty only the first hotkey is accepted. Neither hotkey is read from the environment: the signers an executor trusts are fixed by its image.

An ssh key the validator installs through `/upload_ssh_key` is appended to the container's `~/.ssh/authorized_keys` with a `lium-uploaded-at=<unix time>` comment. The validator removes its key through `/remove_ssh_key` when its job is done, signing the removal message (`datura.ssh_pubkey_removal_blob`: a `lium:remove_ssh_key` line, then the key), which `/upload_ssh_key` never accepts, so a captured removal signed over that message cannot re-add the key; a key still present `EXECUTOR_UPLOADED_KEY_TTL_S` seconds after the upload (default 900) is removed by the executor itself, checked every `EXECUTOR_UPLOADED_KEY_PURGE_INTERVAL_S` seconds (default 60). A key line without that comment was written past `/upload_ssh_key` and is removed at the next purge, which logs how many and their `SHA256:` fingerprints; blank lines and `#` comments stay. `authorized_keys` lives on the disk reserve (`setup_disk_reserve.sh`), so keys uploaded before this release survive the upgrade without the comment. At its first start on this release the executor adds the comment, with the start time, to every key line that lacks it (blank lines and `#` comments are skipped; a stamped line is rewritten as the key, one space, the comment) and logs `legacy keys stamped: N`; those keys then expire `EXECUTOR_UPLOADED_KEY_TTL_S` seconds later like any upload. Lines that already carry the comment keep their own time. The stamp runs once: it writes `~/.ssh/.lium-uploaded-keys-stamped` next to `authorized_keys`, and a later start that finds that file does nothing.
