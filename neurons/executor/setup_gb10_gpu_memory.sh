#!/bin/bash
# On a GB10 the GPU allocates host RAM. The NVIDIA driver keeps freed pages in its own pool, and a page it reuses from
# there is not charged to the pod's memory limit. Turn that pool off: every page is then charged. The driver reads the
# option when it loads, so this holds from the next reboot. A file that is already there is the provider's to change.
HOST="${GB10_SYS_ROOT:-}/proc/1/root"  # the host's filesystem, seen from this pid-host container
CONF="$HOST/etc/modprobe.d/lium-gb10-gpu-memory.conf"
[ "$(uname -m)" = aarch64 ] || exit 0
grep -qs GB10 "$HOST"/proc/driver/nvidia/gpus/*/information || exit 0
[ -e "$CONF" ] || echo "options nvidia NVreg_EnableSystemMemoryPools=0" > "$CONF"
