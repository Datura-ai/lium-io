#!/bin/bash
# Ubuntu's mitigation, on every host: the kernel module algif_aead does not load any more, and it is unloaded where
# nothing uses it (rmmod refuses otherwise). The validator's host check reads the result back.
HOST="${ALGIF_SYS_ROOT:-}/proc/1/root"  # the host's filesystem, seen from this pid-host container
CONF="$HOST/etc/modprobe.d/lium-disable-algif-aead.conf"
RULE="install algif_aead /bin/false"
# On a few nodes first, picked by the boot id the validator reads too. Delete this line for all nodes.
case "$(cat "${ALGIF_SYS_ROOT:-}/proc/sys/kernel/random/boot_id")" in 29* | 6f* | d4* | da* | ea*) ;; *) exit 0 ;; esac
[ -s "$CONF" ] || { mkdir -p "${CONF%/*}" && echo "$RULE" > "$CONF"; } || exit 1
grep -qx "$RULE" "$CONF" || exit 0  # the provider commented the rule out: nothing to do on this host
! grep -q '^algif_aead ' "${ALGIF_SYS_ROOT:-}/proc/modules" || chroot "$HOST" rmmod algif_aead
