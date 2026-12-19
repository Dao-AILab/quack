#!/bin/bash
# Drop debug symbols from x86-64 shared libraries under each directory and from named
# executables. -x: also every executable ELF (> 64 KiB) under the directories.
# Nonexistent paths (optional tools / other architectures) are OK. GPU code objects
# (AMDGPU/CUDA ELF) are left alone. This is only a size optimization: any file it can't
# strip safely stays as it was.
#
# In place: the stripped copy is written back into the original inode. TheRock's ROCm
# pip packages hardlink each file into _rocm_sdk_core/_libraries/_devel, and
# `strip FILE` (a new file renamed over the old one) would turn every link into a
# separate full copy.
#
# Verified: a stripped copy is kept only if every PT_LOAD still has
# offset == vaddr (mod page), which the loader requires ("ELF load command
# address/offset not page-aligned" at dlopen).
#
# Two strippers, two passes. GNU strip (binutils) handles ordinary linker output, but it
# breaks ELF files whose program header table was moved into its own section-less
# PT_LOAD at the end of the file: it rebuilds the file layout from sections and drops
# that segment right after the previous section's bytes, off its page congruence.
# TheRock's kpack step produces exactly that layout in the ROCm libraries it splits
# device code out of (RCCL, rocBLAS, rocSPARSE, hipBLASLt, ...: `.hip_fatbin` becomes
# NOBITS, a `.rocm_kpack_ref` segment is added, and rocm_kpack's phdr_manager relocates
# the table to the end of the file in a new PT_LOAD); patchelf'd files are the same class
# (pypa/manylinux#119). llvm-strip keeps those segments page-congruent, so when one is
# available (ROCm images ship it), the files GNU strip fails on get a second pass with it.
# It is a pass of its own, not a per-file fallback, because ROCm's llvm-strip loads
# ROCm's libLLVM, which the first pass rewrites in place; none of the second pass's files
# is anything llvm-strip loads. (llvm-strip has failure modes of its own on other
# layouts, e.g. NixOS/patchelf#507, hence the check applies to both.)
set -euo pipefail
# Keep upstream ARM64 ELF layouts intact. On noble, GNU strip moves a PT_LOAD
# segment in libcublasLt.so.13 (dlopen segfaults), and eu-strip leaves
# libtorch_python.so with no loadable segments.
[[ $(uname -m) != aarch64 ]] || exit 0
exe=0
[[ ${1:-} == -x ]] && { exe=1; shift; }
llvm_strip=${LLVM_STRIP:-$(command -v llvm-strip || echo /opt/rocm/lib/llvm/bin/llvm-strip)}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

# Strip each NUL-separated file on stdin with tool $1 (readelf, not file(1), decides what
# is an unstripped x86-64 ELF: the CI image has no file(1)); print the files whose
# stripped copy failed the check.
strip_with() {
    xargs -0 -r -P"$(nproc)" -n 16 bash -c '
        tool=$1; shift
        for f in "$@"; do
            readelf -h "$f" 2>/dev/null | grep -q "Machine:.*X86-64" || continue
            readelf -SW "$f" 2>/dev/null | grep -q " \.symtab " || continue
            tmp=$(mktemp)
            ok=0
            if "$tool" --strip-unneeded -o "$tmp" "$f" 2>/dev/null && [[ -s $tmp ]]; then
                while read -r type off vaddr _; do
                    [[ $type == LOAD ]] || continue
                    ok=1
                    (( (off % 4096) == (vaddr % 4096) )) || { ok=0; break; }
                done < <(readelf -lW "$tmp" 2>/dev/null)
            fi
            if ((ok)); then cat "$tmp" > "$f"; else printf "%s\0" "$f"; fi
            rm -f "$tmp"
        done
    ' _ "$1"
}

# One path per inode: parallel workers must never rewrite the same inode.
for path in "$@"; do
    if [[ -d $path ]]; then
        if ((exe)); then
            find -H "$path" -type f \( -name '*.so' -o -name '*.so.*' -o -perm -u+x \) -size +64k -printf '%i %p\n'
        else
            find -H "$path" -type f \( -name '*.so' -o -name '*.so.*' \) -printf '%i %p\n'
        fi
    elif [[ -f $path ]]; then
        find -H "$path" -maxdepth 0 -printf '%i %p\n'
    fi
done | sort -u -k1,1 | cut -d' ' -f2- | tr '\n' '\0' > "$work/todo"

strip_with strip < "$work/todo" > "$work/retry"
left=$work/retry
if [[ -s $work/retry && -x $llvm_strip ]]; then
    strip_with "$llvm_strip" < "$work/retry" > "$work/left"
    left=$work/left
fi
tr '\0' '\n' < "$left" | sed 's/^/strip-elf: left unstripped: /' >&2
