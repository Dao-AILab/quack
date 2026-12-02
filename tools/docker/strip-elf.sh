#!/bin/bash
# Drop debug symbols from shared libraries under each directory and from named
# executables. Nonexistent paths (optional tools / other architectures) are OK.
set -euo pipefail
# Keep upstream ARM64 ELF layouts intact. On noble, GNU strip moves a PT_LOAD
# segment in libcublasLt.so.13 (dlopen segfaults), and eu-strip leaves
# libtorch_python.so with no loadable segments. This is only a size optimization.
[[ $(uname -m) != aarch64 ]] || exit 0
for path in "$@"; do
    if [[ -d $path ]]; then
        find -H "$path" -type f \( -name '*.so' -o -name '*.so.*' \) -print0
    elif [[ -f $path ]]; then
        printf '%s\0' "$path"
    fi
done | xargs -0 -r -P"$(nproc)" -n 16 bash -c '
    for f in "$@"; do
        if command -v file >/dev/null && ! file -b "$f" | grep -q "ELF.*not stripped"; then
            continue
        fi
        strip --strip-unneeded "$f" 2>/dev/null || true
    done
' _
