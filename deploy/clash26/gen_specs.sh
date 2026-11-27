#!/bin/sh
# Regenerate specs.json from ocean/clash26/clash26.h (run from the repo root).
set -e
tmp="${TMPDIR:-/tmp}/clash26_dump_specs"
cc -O0 -w -Iocean/clash26 -Isrc -Iraylib-5.5_macos/include deploy/clash26/dump_specs.c \
    -o "$tmp" -Wl,-undefined,dynamic_lookup
"$tmp" > deploy/clash26/specs.json
echo "wrote deploy/clash26/specs.json"
