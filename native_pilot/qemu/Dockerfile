# QEMU user-mode emulator with the TCG plugin API, plus the trace plugin of the native pilot
# (ADR-033). Debian's qemu-user is built without plugin support, so QEMU is built from source.
FROM debian:trixie
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ninja-build python3 python3-venv pkg-config libglib2.0-dev \
        wget ca-certificates xz-utils flex bison \
    && rm -rf /var/lib/apt/lists/*
ARG QEMU_VERSION=10.0.3
RUN wget -q https://download.qemu.org/qemu-${QEMU_VERSION}.tar.xz \
    && tar xf qemu-${QEMU_VERSION}.tar.xz && cd qemu-${QEMU_VERSION} \
    && ./configure --target-list=aarch64-linux-user --enable-plugins --disable-system \
         --disable-tools --disable-docs --prefix=/opt/qemu \
    && make -j"$(nproc)" && make install \
    && cp include/qemu/qemu-plugin.h /opt/qemu/ \
    && cd / && rm -rf qemu-${QEMU_VERSION} qemu-${QEMU_VERSION}.tar.xz
COPY vmtrace.c /opt/qemu/vmtrace.c
RUN gcc -O2 -shared -fPIC -I/opt/qemu $(pkg-config --cflags glib-2.0) \
        -o /opt/qemu/libvmtrace.so /opt/qemu/vmtrace.c
ENV PATH=/opt/qemu/bin:$PATH
