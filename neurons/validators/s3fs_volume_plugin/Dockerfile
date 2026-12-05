# The s3fs volume plugin the validator installs for every Volume (S3FS_PLUGIN_IMAGE): the upstream driver of
# marcelo-ochoa/docker-volume-plugins at a pinned commit, with s3fs 1.95 built from source. The published mochoa build
# carries Ubuntu 20.04's s3fs 1.86, which resends a failed request without its headers (fixed in s3fs 1.88,
# s3fs-fuse commit 51f65d7): after a network blip the retry goes out unsigned, S3 refuses it and the renter's read
# fails with an I/O error. s3fs must be at least 1.94: 1.93 reports a 4 GiB bucket to statfs, so `df` in a pod shows a
# 4 GB Volume. Built and pushed by .github/workflows/s3fs_volume_plugin.yml.
FROM golang:1.26-bookworm AS driver
ARG DRIVER_COMMIT=4921b1c14f2e3dcdd69a07b52fe276e15de12aab
WORKDIR /src
RUN git init -q . \
 && git fetch -q --depth 1 https://github.com/marcelo-ochoa/docker-volume-plugins.git "$DRIVER_COMMIT" \
 && git checkout -q FETCH_HEAD
# upstream builds with GOPATH `go get` at whatever its dependencies' heads are; these pin them by checksum
COPY go.mod go.sum ./
RUN CGO_ENABLED=0 go build -mod=readonly -trimpath -o /s3fs-volume-plugin ./s3fs-volume-plugin

# s3fs 1.95, the version Ubuntu 26.04 ships, from the upstream tag with one patch: with one fixed part size s3fs can
# write no file over 10,000 x multipart_size (~97.7 GiB at the 10 MB default), far below S3's 5 TiB object limit, and a
# larger part size would make every read miss prefetch and every mount reserve that much more. The patch grows the part
# size along each upload instead (s3fs-growing-part-size.patch, checked by test_partsize.cpp). Configured as Debian's
# package is (--with-gnutls; the package carries no patches), so the patch is the only change in behaviour.
FROM ubuntu:26.04 AS s3fs
ARG S3FS_VERSION=1.95
ARG S3FS_SHA256=0c97b8922f005500d36f72aee29a1345c94191f61d795e2a7b79fb7e3e6f5517
RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential autoconf automake libtool pkgconf curl ca-certificates \
    patch libcurl4-gnutls-dev libfuse-dev libgcrypt20-dev libgnutls28-dev libxml2-dev
WORKDIR /src
COPY s3fs-growing-part-size.patch test_partsize.cpp ./
RUN curl -fsSL -o s3fs.tar.gz "https://github.com/s3fs-fuse/s3fs-fuse/archive/refs/tags/v${S3FS_VERSION}.tar.gz" \
 && echo "${S3FS_SHA256}  s3fs.tar.gz" | sha256sum -c - \
 && tar -xzf s3fs.tar.gz \
 && cd "s3fs-fuse-${S3FS_VERSION}" \
 && patch -p1 < ../s3fs-growing-part-size.patch \
 && g++ -std=c++17 -O2 -I src -o /tmp/test_partsize ../test_partsize.cpp \
 && /tmp/test_partsize \
 && ./autogen.sh \
 && ./configure --with-gnutls CXXFLAGS="-O2 -std=c++17" \
 && make -j"$(nproc)" \
 && install -m 0755 src/s3fs /s3fs

FROM ubuntu:26.04
# the s3fs package brings fuse and the runtime libraries the source build links (same configure); its binary is replaced
RUN apt-get update \
 && apt-get install -y --no-install-recommends s3fs rsyslog tini ca-certificates \
 && mkdir -p /var/lib/rsyslog /var/lib/docker-volumes \
 && rm -rf /var/lib/apt/lists/*
COPY --from=s3fs /s3fs /usr/bin/s3fs
COPY rsyslog.conf /etc/rsyslog.conf
COPY fuse.conf /etc/fuse.conf
COPY --from=driver /s3fs-volume-plugin /
