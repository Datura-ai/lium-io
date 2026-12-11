# static OpenSSH (musl, OpenSSL linked in) for rented pods whose image has no sshd. Every input is pinned in
# versions.env; build.sh passes them. Built twice in CI: both builds and the committed copies must match byte for byte.
ARG ALPINE_IMAGE
FROM ${ALPINE_IMAGE} AS build
ARG APK_PACKAGES
ARG OPENSSL_VERSION
ARG OPENSSL_SHA256
ARG OPENSSH_VERSION
ARG OPENSSH_SHA256
ARG SOURCE_DATE_EPOCH
ENV SOURCE_DATE_EPOCH=${SOURCE_DATE_EPOCH} TZ=UTC LC_ALL=C
RUN apk add --no-cache ${APK_PACKAGES} && apk info -v | sort
WORKDIR /src
RUN wget -q "https://github.com/openssl/openssl/releases/download/openssl-${OPENSSL_VERSION}/openssl-${OPENSSL_VERSION}.tar.gz" \
    && echo "${OPENSSL_SHA256}  openssl-${OPENSSL_VERSION}.tar.gz" | sha256sum -c - \
    && wget -q "https://cdn.openbsd.org/pub/OpenBSD/OpenSSH/portable/openssh-${OPENSSH_VERSION}.tar.gz" \
    && echo "${OPENSSH_SHA256}  openssh-${OPENSSH_VERSION}.tar.gz" | sha256sum -c -
# libcrypto only (no apps, no shared objects): what sshd and ssh-keygen link
RUN umask 022 && tar xzf "openssl-${OPENSSL_VERSION}.tar.gz" && cd "openssl-${OPENSSL_VERSION}" \
    && ./Configure no-shared no-module no-tests no-docs --prefix=/opt/ossl --libdir=lib \
    && make -j"$(nproc)" build_libs && make install_dev
# key-only server: no PAM, Kerberos or SELinux. Paths are the ones the bootstrap uses: binaries in /opt/lium/ssh,
# host keys in /etc/ssh (pod_ssh_host_key.sh writes there), pid file in /run
# Without PAM, sshd refuses every login, keys too, for an account whose shadow field starts with "!" (a locked
# root, `passwd -l`). An image's own sshd (UsePAM yes) admits a key there, so this build does too: it has no
# password login to lock. The grep fails the build if a new OpenSSH drops or renames the define.
RUN umask 022 && tar xzf "openssh-${OPENSSH_VERSION}.tar.gz" && cd "openssh-${OPENSSH_VERSION}" \
    && ./configure --prefix=/opt/lium/ssh --sysconfdir=/etc/ssh --libexecdir=/opt/lium/ssh \
        --with-privsep-path=/var/empty --with-pid-dir=/run --with-ssl-dir=/opt/ossl \
        --without-pam --without-kerberos5 --without-selinux --without-security-key-builtin \
        --with-default-path=/usr/local/bin:/usr/bin:/bin:/opt/lium/ssh/bin \
        --with-superuser-path=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
        --with-ldflags=-static --with-cflags="-ffile-prefix-map=/src=." \
    && grep -q '^#define LOCKED_PASSWD_PREFIX ' config.h && sed -i '/^#define LOCKED_PASSWD_PREFIX /d' config.h \
    && make -j"$(nproc)" sshd sshd-session sshd-auth ssh-keygen sftp-server \
    && mkdir /out \
    && for f in sshd sshd-session sshd-auth ssh-keygen sftp-server; do strip -o "/out/$f" "$f"; done \
    && cd /out && for f in *; do if readelf -l "$f" | grep -q INTERP; then echo "$f is not static"; exit 1; fi; done \
    && sha256sum * > SHA256SUMS

FROM scratch AS out
COPY --from=build /out/ /
