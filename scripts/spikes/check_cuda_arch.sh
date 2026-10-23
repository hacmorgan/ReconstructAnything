#!/usr/bin/env bash
# List the GPU architectures (SASS and PTX) embedded in an install's CUDA code.
# Usage: check_cuda_arch.sh <install-dir>
# Env:   CUOBJDUMP  path to cuobjdump (default: /opt/cuda/bin/cuobjdump, else PATH)
#
# cuobjdump is tried first. A cuobjdump newer than the binary often aborts part
# way ("Invalid ELF", "Support for 'sm_30' has been removed" — CUDA 13 on a
# CUDA 10-12 build), so on any fatal error the fatbin entry headers are parsed
# directly instead; that gives the full list regardless of toolkit version.
set -euo pipefail

if [[ $# -ne 1 || ! -d $1 ]]; then
    echo "usage: $(basename "$0") <install-dir>" >&2
    exit 2
fi
install_dir=$1

if [[ -z ${CUOBJDUMP:-} ]]; then
    if [[ -x /opt/cuda/bin/cuobjdump ]]; then
        CUOBJDUMP=/opt/cuda/bin/cuobjdump
    else
        CUOBJDUMP=$(command -v cuobjdump || true)
    fi
fi
if [[ -z $CUOBJDUMP || ! -x $CUOBJDUMP ]]; then
    echo "cuobjdump not found; set CUOBJDUMP" >&2
    exit 1
fi

# Unique, version-sorted sm_XX tokens from a cuobjdump listing.
archs() {
    grep -oE 'sm_[0-9]+[a-z]?' | sort -u -V | paste -sd' ' - || true
}

# Fatbin layout: container header (magic 0xBA55ED50, u16 version, u16 header
# size, u64 body size) followed by entries (u16 kind 1=PTX 2=ELF, u16 version,
# u32 header size, u64 padded payload size, ..., u32 sm version at +28).
parse_fatbin_headers() {
    python3 -I - "$1" <<'PY'
import mmap, struct, sys
kinds = {1: set(), 2: set()}
with open(sys.argv[1], "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as m:
    pos = m.find(b"\x50\xed\x55\xba")
    while pos != -1:
        _, _, hsize, body = struct.unpack_from("<IHHQ", m, pos)
        end, e = pos + hsize + body, pos + hsize
        while hsize == 16 and e + 32 <= min(end, len(m)):
            kind, _, ehs, payload = struct.unpack_from("<HHIQ", m, e)
            sm = struct.unpack_from("<I", m, e + 28)[0]
            if kind in kinds and 10 <= sm < 1000:
                kinds[kind].add(sm)
            if ehs == 0:
                break
            e += ehs + payload
        pos = m.find(b"\x50\xed\x55\xba", max(end, pos + 4))
fmt = lambda s: " ".join(f"sm_{v}" for v in sorted(s)) or "-"
print(f"  SASS: {fmt(kinds[2])}\n  PTX:  {fmt(kinds[1])}")
PY
}

found=0
while IFS= read -r -d '' f; do
    # Cheap prefilter: CUDA objects carry an .nv_fatbin section.
    grep -qa '\.nv_fatbin' "$f" 2>/dev/null || continue
    found=1
    printf '%s\n' "${f#"$install_dir"/}"
    elf_out=$("$CUOBJDUMP" --list-elf "$f" 2>&1 || true)
    ptx_out=$("$CUOBJDUMP" --list-ptx "$f" 2>&1 || true)
    if fatal=$(printf '%s\n%s\n' "$elf_out" "$ptx_out" | grep -m1 -oE 'fatal.*'); then
        printf '  (cuobjdump %s; parsed fatbin headers instead)\n' "$fatal"
        parse_fatbin_headers "$f"
        continue
    fi
    sass=$(archs <<<"$elf_out")
    ptx=$(archs <<<"$ptx_out")
    printf '  SASS: %s\n  PTX:  %s\n' "${sass:--}" "${ptx:--}"
done < <(find "$install_dir" -type f \( -name '*.so' -o -name '*.so.*' -o -perm -u+x \) -print0)

if [[ $found -eq 0 ]]; then
    echo "no CUDA device code found under $install_dir" >&2
    exit 1
fi
