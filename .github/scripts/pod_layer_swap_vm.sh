#!/bin/bash
# Runs pod_layer_swap_gate.py in a throwaway KVM machine with its own kernel, Docker, Sysbox and disk, because the gate
# cuts the power. Usage: pod_layer_swap_vm.sh <ubuntu: jammy|noble> <docker version> <store: xfs|ext4|containerd>
#   xfs = overlay2 with disk limits (XFS pquota), ext4 = overlay2 without, containerd = Docker's containerd image store
set -euo pipefail
ubuntu=$1 docker=$2 store=$3
repo=$(cd "$(dirname "$0")/../.." && pwd)
work=$(mktemp -d); cd "$work"

image=$ubuntu-server-cloudimg-amd64.img
curl -fsSLO "https://cloud-images.ubuntu.com/$ubuntu/current/$image"
curl -fsSL "https://cloud-images.ubuntu.com/$ubuntu/current/SHA256SUMS" | grep " \*$image\$" | sha256sum -c -
qemu-img create -q -f qcow2 -b "$image" -F qcow2 root.qcow2 200G  # sparse
qemu-img create -q -f qcow2 data.qcow2 200G  # sparse
ssh-keygen -q -t ed25519 -N '' -f key
printf '#cloud-config\ndisable_root: false\nssh_authorized_keys: ["%s"]\n' "$(cat key.pub)" > user-data
cloud-localds seed.iso user-data

# writeback without a flush on exit: what the machine had not synced is lost with its power, as on a real one
sudo qemu-system-x86_64 -enable-kvm -cpu host -smp "$(nproc)" -m 8G -display none -serial file:serial.log -daemonize \
    -pidfile qemu.pid -netdev user,id=net,hostfwd=tcp:127.0.0.1:2222-:22 -device virtio-net-pci,netdev=net \
    -drive file=root.qcow2,if=virtio -drive file=data.qcow2,if=virtio -drive file=seed.iso,if=virtio,format=raw,readonly=on
trap 'sudo kill "$(sudo cat "$work/qemu.pid")"; sudo tail -n 30 "$work/serial.log"' EXIT
options=(-i key -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=5
         -o ServerAliveInterval=5 -o ServerAliveCountMax=6)
vm() { ssh "${options[@]}" -p 2222 root@127.0.0.1 "$@"; }
wait_up() { for _ in $(seq 120); do vm true 2>/dev/null && return; sleep 2; done; echo "the machine did not come up"; exit 1; }
wait_up
vm cloud-init status --wait >/dev/null || true

scp -q "${options[@]}" -P 2222 "$repo/neurons/executor/nvidia_docker_sysbox_setup.sh" \
    "$repo/neurons/validators/src/miner_jobs/pod_layer_swap.py" "$repo/.github/scripts/pod_layer_swap_gate.py" root@127.0.0.1:
vm bash -s -- "$ubuntu" "$docker" "$store" <<'SETUP'
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
sysbox=$(sed -n 's/^SYSBOX_VERSION="\(.*\)"/\1/p' nvidia_docker_sysbox_setup.sh)
curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
echo "deb [signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu $1 stable" > /etc/apt/sources.list.d/docker.list
curl -fsSL -o sysbox.deb "https://github.com/nestybox/sysbox/releases/download/v$sysbox/sysbox-ce_$sysbox.linux_amd64.deb"
mkfs.xfs -q /dev/vdb; mkdir -p /data /etc/docker; mount -o pquota /dev/vdb /data
echo '/dev/vdb /data xfs pquota 0 0' >> /etc/fstab
case $3 in
    xfs) root=/data/docker driver=overlay2 containerd=false ;;
    ext4) root=/var/lib/docker driver=overlay2 containerd=false ;;
    containerd) root=/var/lib/docker driver=overlayfs containerd=true ;;
esac
# the address pools are what the Sysbox package insists on
cat > /etc/docker/daemon.json <<JSON
{"data-root": "$root", "storage-driver": "$driver", "features": {"containerd-snapshotter": $containerd},
 "bip": "172.20.0.1/16", "default-address-pools": [{"base": "172.25.0.0/16", "size": 24}]}
JSON
apt-get -qq update
apt-get -qq install -y jq rsync fuse3 "docker-ce=5:$2-*" "docker-ce-cli=5:$2-*" containerd.io docker-buildx-plugin ./sysbox.deb >/dev/null
bash nvidia_docker_sysbox_setup.sh --install-runtime-wrapper
sysbox-runc --version | head -3
SETUP
vm bash -s <<'MEASURE'
python3 -u pod_layer_swap_gate.py run full_quota > gate.log 2>&1 < /dev/null &
gate=$!
for _ in $(seq 70); do
  sleep 4; kill -0 $gate 2>/dev/null || break
  j=$(ls -t /var/lib/lium-pod-layer-swap/*.json 2>/dev/null | head -n 1)
  [ -n "$j" ] && [ $(( $(date +%s) - $(stat -c %Y "$j") )) -gt 60 ] && break
done
echo "=== gate"; tail -n 40 gate.log
ps -eo pid,ppid,etimes,stat,wchan:20,args --forest | grep -E 'docker|sysbox|rsync|gate|swap|runc|journalctl' | grep -v grep | cut -c1-230
echo "=== sysbox-mgr"; journalctl --no-pager -o short-precise -u sysbox-mgr | tail -n 40 | cut -c1-420
echo "=== docker"; journalctl --no-pager -o short-precise -u docker -u containerd | grep -iE 'warn|error|timeout' | tail -n 25 | cut -c1-420
docker ps -a --no-trunc --format '{{.ID}} {{.Names}} {{.Status}}'
echo "=== journals"; tail -n +1 /var/lib/lium-pod-layer-swap/*.json
for c in $(docker ps -aq); do echo "== $c"; journalctl --quiet --no-pager --output=cat --reverse --lines=3 --grep=$c _SYSTEMD_INVOCATION_ID=$(systemctl show --property=InvocationID --value sysbox-mgr); done
pkill -f pod_layer_swap; exit 1
MEASURE
exit
vm python3 pod_layer_swap_gate.py arm || true  # the connection dies with the machine
wait_up
vm systemctl is-system-running --wait || true
vm python3 pod_layer_swap_gate.py check
