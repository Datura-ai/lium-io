#!/bin/bash
# Runs pod_layer_swap_gate.py in a throwaway KVM machine with its own kernel, Docker, Sysbox and disk, because the gate
# cuts the power. Usage:
# pod_layer_swap_vm.sh <ubuntu: jammy|noble> <kernel: 6.8|7.0> <docker version> <sysbox version> <store> <part> [cases]
#   store: xfs = overlay2 with disk limits (XFS pquota), ext4 = overlay2 without, containerd = Docker's containerd image store
#   part: cases or power_cut of the gate, or validator = e2e/tests/recreate against this machine (cases: pytest -k)
set -euo pipefail
ubuntu=$1 kernel=$2 docker=$3 sysbox=$4 store=$5 part=$6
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
sudo qemu-system-x86_64 -enable-kvm -cpu host -smp "$(nproc)" -m 12G -display none -serial file:serial.log -daemonize \
    -pidfile qemu.pid -netdev user,id=net,hostfwd=tcp:127.0.0.1:2222-:22 -device virtio-net-pci,netdev=net \
    -drive file=root.qcow2,if=virtio -drive file=data.qcow2,if=virtio -drive file=seed.iso,if=virtio,format=raw,readonly=on
trap 'sudo kill "$(sudo cat "$work/qemu.pid")"; sudo tail -n 30 "$work/serial.log"' EXIT
options=(-i key -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=5
         -o ServerAliveInterval=5 -o ServerAliveCountMax=6)
vm() { ssh "${options[@]}" -p 2222 root@127.0.0.1 "$@"; }
wait_up() { for _ in $(seq 120); do vm true 2>/dev/null && return; sleep 2; done; echo "the machine did not come up"; exit 1; }
wait_up
vm cloud-init status --wait >/dev/null || true
release=$(vm . /etc/os-release '&&' echo '$VERSION_ID')
if ! vm uname -r | grep "^$kernel\."; then  # the later kernel of the same Ubuntu
    vm "apt-get -qq update && DEBIAN_FRONTEND=noninteractive apt-get -qq install -y linux-image-virtual-hwe-$release >/dev/null"
    vm reboot || true
    sleep 10; wait_up
    vm uname -r | grep "^$kernel\."
fi

scp -q "${options[@]}" -P 2222 "$repo/neurons/executor/nvidia_docker_sysbox_setup.sh" \
    "$repo/neurons/validators/src/miner_jobs/pod_layer_swap.py" "$repo/.github/scripts/pod_layer_swap_gate.py" root@127.0.0.1:
vm bash -s -- "$ubuntu" "$docker" "$store" "$sysbox" <<'SETUP'
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
echo "deb [signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu $1 stable" > /etc/apt/sources.list.d/docker.list
case $4 in
    0.6.*) sysbox=https://downloads.nestybox.com/sysbox/releases/v$4/sysbox-ce_$4-0.linux_amd64.deb ;;
    *) sysbox=https://github.com/nestybox/sysbox/releases/download/v$4/sysbox-ce_$4.linux_amd64.deb ;;
esac
curl -fsSL -o sysbox.deb "$sysbox"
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
# Sysbox looks for a pod's folder here only and drops the pod's inner Docker data when it is missing (DAH-8784)
[ -e /var/lib/docker/containers ] || { mkdir -p /var/lib/docker; ln -s "$root/containers" /var/lib/docker/containers; }
bash nvidia_docker_sysbox_setup.sh --install-layer-reset
for service in sysbox-fs sysbox-mgr; do  # as our installer does: Sysbox gives up on a slow boot otherwise
    mkdir -p /etc/systemd/system/$service.service.d
    printf '%s\n' "[Service]" "TimeoutStartSec=90" "Restart=on-failure" "RestartSec=5" > /etc/systemd/system/$service.service.d/lium-restart.conf
done
systemctl daemon-reload
sysbox-runc --version | head -3
for _ in 1 2; do  # no pod starts before sysbox-fs listens
    timeout 60 bash -c 'until [ -S /run/sysbox/sysfs.sock ]; do sleep 1; done' && exit
    systemctl status --no-pager sysbox sysbox-mgr sysbox-fs || true; journalctl --no-pager -u sysbox-fs -u sysbox-mgr | tail -n 40
    systemctl restart sysbox
done
exit 1
SETUP
if [ "$part" = cases ]; then vm python3 pod_layer_swap_gate.py run; exit; fi
if [ "$part" = validator ]; then
    git -C "$repo" archive HEAD e2e datura lium_protocol neurons | vm 'mkdir repo && tar x -C repo'
    rc=0
    # E2E_GPU=1 is "the executor uses the host's own Docker"; the hook gives the pods no GPU
    vm "PART='${7:-}' bash -s" <<'RUN' || rc=$?
apt-get -qq install -y make docker-compose-plugin >/dev/null
install -m 755 repo/e2e/dind/nvidia-container-runtime-hook /usr/bin/ && systemctl restart docker
export PART
E2E_GPU=1 SUITES=recreate T_BUILD=45m T_SUITE=100m repo/e2e/gate.sh
RUN
    mkdir -p "$repo/e2e/artifacts"
    vm tar c -C repo/e2e/artifacts . | tar x -C "$repo/e2e/artifacts"
    exit $rc
fi
vm python3 pod_layer_swap_gate.py arm || true  # the connection dies with the machine
wait_up
vm systemctl is-system-running --wait || true
vm 'timeout 180 bash -c "until [ -S /run/sysbox/sysfs.sock ]; do sleep 1; done" || { journalctl --no-pager -b -u sysbox-fs -u sysbox-mgr | tail -n 40; exit 1; }'
vm python3 pod_layer_swap_gate.py check
