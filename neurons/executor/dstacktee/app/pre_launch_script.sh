chmod +x /usr/bin/containerd-shim-runc-v2
# Containers never open connections to the VM host: only the guest itself talks to the host, and not through a
# container bridge. The host is the guest's default gateway (QEMU user networking puts the host's own services
# there). Replies to inbound traffic still pass. Set first, before the docker restart below brings back the
# rentals of an earlier boot, and before any step that can stop the boot; DOCKER-USER rules survive the restart.
# The rule goes on the iptables backend that holds docker's DOCKER-USER chain; a boot that cannot find the host or
# add the rule stops here.
host_egress_failed() {
    echo "pre-launch: host egress rule failed: $1" >&2
    exit 1
}
VM_HOST=$(ip -4 route show default 2>/dev/null | awk '$2 == "via" {print $3; exit}')
[ -n "$VM_HOST" ] || host_egress_failed "no IPv4 default gateway"
IPT=iptables-nft
$IPT -L DOCKER-USER -n >/dev/null 2>&1 || IPT=iptables-legacy
out=$($IPT -I DOCKER-USER -d "$VM_HOST/32" -m conntrack --ctstate NEW -j DROP 2>&1) || host_egress_failed "$out"
# No container network has IPv6, so the guest forwards no IPv6 at all: container traffic cannot be routed out of
# the VM over IPv6, to the host's IPv6 addresses or anywhere else. A guest without an IPv6 stack has nothing to
# turn off. Run again once dockerd is back up, since dockerd turns forwarding on for an IPv6 network.
ipv6_forwarding_off() {
    sysctl -n net.ipv6.conf.all.forwarding >/dev/null 2>&1 || return 0
    out=$(sysctl -w net.ipv6.conf.all.forwarding=0 2>&1) || host_egress_failed "$out"
    [ "$(sysctl -n net.ipv6.conf.all.forwarding 2>&1)" = 0 ] || host_egress_failed "IPv6 forwarding still on"
}
ipv6_forwarding_off
# dstack-nvidia-0.5.11 bakes upstream sysbox CE 0.6.7, which rejects --gpus
# (docker device requests) and so fails the SN51 sysbox/GPU compatibility
# check. Stop the baked daemons and force-install the Datura sysbox build
# (GPU-capable, same topology as prod 0.5.5 CVMs). The installer skips itself
# whenever any sysbox-mgr.service unit-file exists -- on 0.5.11 the baked
# /usr/lib unit always matches -- so stub out its check_existing gate; the
# units it drops into /run/systemd/system then shadow the baked /usr/lib ones.
systemctl unmask sysbox-mgr sysbox-fs 2>/dev/null || true
systemctl stop sysbox-mgr sysbox-fs 2>/dev/null || true
systemctl disable sysbox-mgr sysbox-fs 2>/dev/null || true
# Keep the guest's own rsync (built against its glibc; sysbox needs it): the installer's is a static glibc build
# whose user/group lookups load the guest's libc.so.6 and die with a divide error in __libc_early_init (DAH-6549).
# Without a GPU-capable sysbox the node fails every validator sysbox check, so a failed step here stops
# the boot with docker's own error on the console instead of starting the executor without it.
sysbox_setup_failed() {
    echo "pre-launch: sysbox setup failed: $1" >&2
    [ -n "${2:-}" ] && printf '%s\n' "$2" | tail -n 20 >&2
    exit 1
}
SYSBOX_INSTALLER=dstacktee/dstack-sysbox-installer:1.0.0@sha256:2f5dbea99176f3ea0362b85346b31b1160bfb70c1d98d1c8d375d57782127dd1
# pulled only when not cached: a registry outage must not stop a CVM whose installer is already on disk
docker image inspect "$SYSBOX_INSTALLER" >/dev/null 2>&1 \
    || out=$(docker pull "$SYSBOX_INSTALLER" 2>&1) || sysbox_setup_failed "docker pull $SYSBOX_INSTALLER" "$out"
out=$(docker run --rm --privileged --pid=host --net=host -v /:/host "$SYSBOX_INSTALLER" bash -c "sed -i -e '/^check_existing() {/,/^}/c\\check_existing() { return 0; }' -e 's#cp /usr/local/bin/rsync /host/usr/bin/#:#' /usr/local/bin/install-sysbox-complete.sh && /usr/local/bin/install-sysbox-complete.sh" 2>&1) || sysbox_setup_failed "installer run" "$out"
out=$(systemctl restart docker 2>&1) || sysbox_setup_failed "docker restart" "$out"
# docker's own IPv6 stays off (no daemon.json "ipv6": true, no IPv6 network): an IPv6 network would give containers
# an IPv6 path again
nets=$(docker network ls --format '{{.Name}} {{.IPv6}}' 2>&1) || host_egress_failed "docker network ls: $nets"
case "$nets" in *" true"*) host_egress_failed "docker network with IPv6: $nets" ;; esac
ipv6_forwarding_off
docker info --format '{{json .Runtimes}}' 2>/dev/null | grep -q '"sysbox-runc"' \
    || sysbox_setup_failed "sysbox-runc missing from docker runtimes" "$(docker info 2>&1)"
# the same runtime + --gpus pair the validator's sysbox check runs
out=$(docker run --rm --runtime=sysbox-runc --gpus all daturaai/compute-subnet-executor:latest nvidia-smi -L 2>&1) \
    || sysbox_setup_failed "docker run --runtime=sysbox-runc --gpus all" "$out"
# Warm the images the validator's sysbox/DinD probes run, so first-cycle
# probes don't burn their timeout budget on multi-GB registry pulls.
docker pull daturaai/dind:0.0.1 >/dev/null 2>&1 || true
docker pull daturaai/compute-subnet-executor:latest >/dev/null 2>&1 || true
