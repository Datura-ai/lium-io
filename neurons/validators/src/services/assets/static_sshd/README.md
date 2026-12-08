# Pinned static sshd for rented pods (DAH-7425)

A rented pod whose image has no sshd used to get one from `apt-get install openssh-server`, from the image's own
package mirrors, at rent time. When those mirrors were down, the pod came up with no SSH. With `STATIC_SSHD_ENABLED`
on, the validator copies this pinned build into the pod instead, and no package manager runs. An image that ships its
own sshd keeps it.

## What is here

- `versions.env`: every input of the build (Alpine image by digest, OpenSSL and OpenSSH versions with their sha256,
  the OpenSSH release key fingerprint, a fixed `SOURCE_DATE_EPOCH`) and the `CRITICAL` flag.
- `Dockerfile`, `build.sh`: a static, stripped musl build of `sshd`, `sshd-session`, `sshd-auth`, `sftp-server` and
  `ssh-keygen` with OpenSSL's libcrypto linked in. Key-only: no PAM, no Kerberos.
- `x86_64/`, `aarch64/`: the committed binaries and their `SHA256SUMS`. The validator refuses a build whose files do
  not match it (`services/static_sshd.py`).

`.github/workflows/static-sshd.yml` checks the OpenSSH signature against the pinned key, builds twice per
architecture (both outputs must match byte for byte), compares with the committed copy, uploads the build as the
`static-sshd-<arch>` artifact, and runs a smoke test in images without sshd (key login, no password login, sftp,
and a critical push onto the running sshd).

## In a pod

At create or restart (`docker_service._copy_static_sshd`): probe the pod; if the image has no sshd, copy each file
to `/opt/lium/ssh` (checked against its sha256 inside the pod, then moved into place), write `SHA256SUMS` there as the
pod's stamp, and run `sshd_bootstrap.sh --static-dir /opt/lium/ssh`. The bootstrap writes a key-only `sshd_config`
next to the binaries, adds the `sshd` privilege separation user if missing, generates missing host keys in
`/etc/ssh`, starts sshd, and its watchdog restarts the same build. A pod whose stamp already matches is not copied
again. If the copy fails, the bootstrap fails on the missing build; it never falls back to the mirrors.

**Readiness means SSH, not tools (decided).** A package-installed sshd brought `python3`, `wget`, CA certificates
and the ssh client in the same `apt-get` run, before sshd started, so on an image without them a pod was ready only
once the mirrors had served everything, and a mirror outage meant no pod at all. With the pinned build, the pod is
reported ready as soon as its sshd serves; those tools come from the image's mirrors in the background, and the
watchdog re-runs an unfinished install every 5 minutes. So on an image that has neither sshd nor `python3` (a plain
Ubuntu image, for example), `python3` can be missing for the first minutes after the pod is ready, and for as long
as the image's mirrors are down. Waiting for the tools before readiness would put the mirrors back on the rent path,
which is what this build removes. An image that needs `python3` from its first second should ship it.
`/run/lium-extras.done` in the pod marks the install finished; `/tmp/lium-extras.log` is its log.

## CVE updates

One named owner and one named cover, recorded on the DAH-7425 ticket, watch OpenSSH and OpenSSL security releases.

- Critical OpenSSH or OpenSSL CVE (remote code execution or authentication bypass reachable before login, or as the
  security reviewer rates it): a merged fix within 72 hours of the upstream release.
- Any other OpenSSH or OpenSSL security release: within 14 days.

Steps:

1. Bump `OPENSSL_VERSION`/`OPENSSH_VERSION` and their `*_SHA256` in `versions.env` (and `ALPINE_IMAGE` if needed).
   Take each sha256 from the upstream release page and check the tarball you download against it.
2. Set `CRITICAL=1` for a critical CVE, `CRITICAL=0` otherwise.
3. Open the PR. The `static-sshd` workflow fails on "the committed build is this build" and uploads
   `static-sshd-x86_64` and `static-sshd-aarch64`. Commit their contents into `x86_64/` and `aarch64/` and push;
   the workflow is green when the committed files are the build.
4. Merge and deploy the validator.

What reaches pods:

- `CRITICAL=0`: new and restarted pods get the new build. Running pods keep theirs until their next create or restart.
- `CRITICAL=1`: also running pods. `StaticSshdPushCheck` runs on every rented node's check: for each running rented pod
  that carries an older stamp, it copies the new files and sends SIGHUP to the pod's sshd, which re-executes itself
  from the new file. The stamp is written only after the reload is confirmed, so a pod whose reload did not happen
  stays on the older stamp and is pushed again on the next check. Open sessions keep the old binary until they end; new logins get the new
  one. Pods on their image's own sshd have no stamp and are never touched. The push is not scored and is skipped on a
  dry-run validator. Set `CRITICAL` back to 0 in the next pin change.

## Rollout and rollback

`STATIC_SSHD_ENABLED` (validator setting, default on, so a critical pin reaches pods with no per-deployment step).
Off is the rollback: behaviour is as before (apt install from the image's mirrors) and no push runs. Turning it off again stops new copies and pushes; pods that already run the static build
keep it until their next restart, when they go back to the apt path.
