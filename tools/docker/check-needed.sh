#!/usr/bin/env bash
# Usage: check-needed [--allow SONAME]... DIR...
# Fail if any ELF file under DIR has a DT_NEEDED entry that no file in the image provides
# (by name): size cleanups must not delete a library something still links. --allow
# names an optional dependency that is known to be absent (e.g. an ICD loader).
set -uo pipefail
allow=()
while [[ ${1:-} == --allow ]]; do allow+=("$2"); shift 2; done
avail=$(mktemp)
{
    find / -xdev \( -name '*.so' -o -name '*.so.*' \) \( -type f -o -type l \) -printf '%f\n' 2>/dev/null
    printf '%s\n' "${allow[@]}"
} | sort -u > "$avail"
missing=$(find "$@" -type f \( -name '*.so' -o -name '*.so.*' -o -perm -u+x \) -size +1k -printf '%i %p\n' 2>/dev/null |
    sort -u -k1,1 | cut -d' ' -f2- | tr '\n' '\0' |
    xargs -0 -r -P"$(nproc)" -n 64 sh -c \
        'for f; do readelf -d "$f" 2>/dev/null | sed -n "s|.*(NEEDED).*\[\(.*\)\]|\1 $f|p"; done' sh |
    sort -u | while read -r lib f; do grep -qxF "$lib" "$avail" || echo "  $lib <- $f"; done)
rm -f "$avail"
if [[ -n $missing ]]; then
    echo "missing shared libraries:" >&2
    echo "$missing" >&2
    exit 1
fi
