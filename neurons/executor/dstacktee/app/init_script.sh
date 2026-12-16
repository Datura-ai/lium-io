# Containers never open connections to the VM host (the default gateway, where QEMU user networking puts the host's
# own services): only the VM's own system talks to it, and not through a container bridge. dstack runs this script in
# dstack-prepare.service, which is ordered before docker.service, so the rule exists before dockerd starts any
# container. dockerd keeps an existing DOCKER-USER chain and sends forwarded traffic through it first; plain
# `iptables` is the binary dockerd runs. IPv6 forwarding goes off, so containers have no IPv6 path out of the VM.
# A boot that cannot do either stops here and dstack reboots it. dstack sources this script: lium_ names only.
lium_host_egress_failed() {
    echo "init: host egress rule failed: $1" >&2
    exit 1
}
lium_vm_host=$(ip -4 route show default 2>/dev/null | awk '$2 == "via" {print $3; exit}')
[ -n "$lium_vm_host" ] || lium_host_egress_failed "no IPv4 default gateway"
iptables -N DOCKER-USER 2>/dev/null || true
lium_out=$(iptables -I DOCKER-USER -d "$lium_vm_host/32" -m conntrack --ctstate NEW -j DROP 2>&1) \
    || lium_host_egress_failed "$lium_out"
if sysctl -n net.ipv6.conf.all.forwarding >/dev/null 2>&1; then
    lium_out=$(sysctl -w net.ipv6.conf.all.forwarding=0 2>&1) || lium_host_egress_failed "$lium_out"
    [ "$(sysctl -n net.ipv6.conf.all.forwarding 2>&1)" = 0 ] || lium_host_egress_failed "IPv6 forwarding still on"
fi

# Securely extract whitelisted environment variables from .user-config JSON
# This prevents code execution and only allows variables defined in .env.example
WHITELIST="\
INTERNAL_PORT \
EXTERNAL_PORT \
SSH_PORT \
SSH_PUBLIC_PORT \
RENTING_PORT_RANGE \
RENTING_PORT_MAPPINGS \
MINER_HOTKEY_SS58_ADDRESS \
VALIDATOR_HOTKEY_SS58_ADDRESS \
ENABLE_TDX_ATTESTATION \
ENABLE_GPU_ATTESTATION \
GPU_ATTESTATION_ARCH \
EXECUTOR_LOCAL_VERIFY_ENABLED \
LOCAL_VERIFY_MAX_DEADLINE_SECONDS \
LOCAL_VERIFY_INTENT_WINDOW_SECONDS \
EXECUTOR_SSH_SOURCE_PIN \
"

if [ -f .host-shared/.user-config ]; then
    # Rebuild .env file from JSON with whitelist filtering
    >.env # Clear/create .env file

    for var_name in $WHITELIST; do
        # Use jq to safely extract value from JSON object
        value=$(cat .host-shared/.user-config | jq -r ".env_vars.${var_name} // empty")

        if [ -n "$value" ]; then
            # Write to .env file and emit event to RTMR
            echo "${var_name}=${value}" >>.env
            dstack-util extend --event "env-${var_name}" --payload "$(echo -n $value | dstack-util hex)"
        fi
    done

    echo "INFO: Environment variables loaded from .user-config"
else
    echo "WARNING: .user-config not found, skipping environment variable loading"
fi
# QEMU user networking shows sshd 10.0.2.2, never the validator's address, so a CVM pins no source unless its config asks
grep -q '^EXECUTOR_SSH_SOURCE_PIN=' .env 2>/dev/null || echo "EXECUTOR_SSH_SOURCE_PIN=false" >>.env
dstack-util extend --event "env_end" --payload ""
