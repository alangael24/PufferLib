#!/bin/sh
# Regenerate the card specs JSON from a clash26 sim header (run from the repo root).
#   deploy/clash26/gen_specs.sh                  -> specs_v44.json from ocean/clash26 (109 cards)
#   deploy/clash26/gen_specs.sh deploy/clash26/sim_v4 deploy/clash26/specs.json   (v4.2-v4.3, 45)
set -e
hdr="${1:-ocean/clash26}"
out="${2:-deploy/clash26/specs_v44.json}"
tmp="${TMPDIR:-/tmp}/clash26_dump_specs"
cc -O0 -w -I"$hdr" -Iocean/clash26 -Isrc -Iraylib-5.5_macos/include deploy/clash26/dump_specs.c \
    -o "$tmp" -Wl,-undefined,dynamic_lookup
"$tmp" > "$out"
echo "wrote $out"
