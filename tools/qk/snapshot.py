"""Index CuTe dumps on any host; run CUDA tools only at capture time."""

import hashlib
import io
import json
import re
import struct
from collections import Counter, defaultdict
from pathlib import Path

from . import sass


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def cubin_sections(blob):
    """Use pyelftools for ELF; read NVIDIA's per-symbol EIATTR records offline."""
    try:
        from elftools.common.exceptions import ELFError
        from elftools.elf.elffile import ELFFile
    except ImportError as exc:
        raise RuntimeError("install pyelftools to inspect .cubin files") from exc

    try:
        elf = ELFFile(io.BytesIO(blob))
        if elf["e_machine"] != "EM_CUDA" or not elf.little_endian:
            raise ValueError("expected a little-endian CUDA ELF")
        sections = list(elf.iter_sections())
    except ELFError as exc:
        raise ValueError(f"invalid cubin: {exc}") from exc
    info = defaultdict(dict)
    shared = {}
    constants = defaultdict(dict)
    for section in sections:
        # Bank 0 is launch parameters. The other banks can change literals
        # and jump tables without changing a single instruction.
        if m := re.fullmatch(r"\.nv\.constant([1-9]\d*)(?:\.(.+))?", section.name):
            constants[m[2]][m[1]] = digest(section.data())
        if section.name.startswith(".nv.shared."):
            shared[section.name.removeprefix(".nv.shared.")] = section.data_size
        if section.name != ".nv.info":
            continue
        data = section.data()
        pos = 0
        while pos + 4 <= len(data):
            fmt, attr, length = struct.unpack_from("<BBH", data, pos)
            pos += 4
            if fmt != 4:  # inline attributes have no payload
                continue
            if attr in (0x2F, 0x11) and length == 8 and pos + length <= len(data):
                symbol, value = struct.unpack_from("<II", data, pos)
                info[symbol]["registers" if attr == 0x2F else "frame_bytes"] = value
            pos += length
    contents = {}
    for section in sections:
        if not section.name.startswith(".text."):
            continue
        name = section.name.removeprefix(".text.")
        if name in contents:
            raise ValueError(f"duplicate code section: {name}")
        data = section.data()
        if not data or len(data) != section.data_size:
            raise ValueError(f"empty or truncated code section: {name}")
        metrics = dict(info[section["sh_info"] & 0xFFFFFF], text_bytes=len(data))
        if name in shared:
            metrics["static_smem"] = shared[name]
        contents[name] = {"text_sha256": digest(data), "resources": metrics}
        if constants:
            contents[name]["constants"] = {
                **{f"global:{k}": v for k, v in constants.get(None, {}).items()},
                **constants.get(name, {}),
            }
    if not contents:
        raise ValueError("no .text.* sections in cubin")
    return contents


def _sass(code, labels, name, entry):
    # Compare resolved targets, not nvdisasm's arbitrary label numbering.
    # Preserve references we can't resolve, e.g. in stripped .live dumps.
    def target(m):
        if m[1] == name:
            return "`(<self>)"
        return f"`(#{labels[m[1]]})" if m[1] in labels else m[0]

    lines = [re.sub(r"`\(([^)]+)\)", target, line) if "`" in line else line for _, line in code]
    ops = [re.sub(r"^@\S+\s+", "", line).split()[0] for line in lines]
    counts = Counter(ops)
    entry.update(
        instructions=lines, opcodes=dict(counts), order_sha256=digest("\n".join(ops).encode())
    )
    entry["resources"].update(
        non_nop=len(lines) - counts["NOP"],
        local_ops=sum(n for op, n in counts.items() if op.startswith(("LDL", "STL"))),
    )


def _index(files):
    blobs = {ext: path.read_bytes() for ext, path in files.items()}
    result = {
        "files": {
            ext: {"path": path.name, "sha256": digest(blobs[ext])} for ext, path in files.items()
        }
    }
    sections = cubin_sections(blobs["cubin"]) if "cubin" in blobs else {}
    for ext in ("sass", "live"):
        if ext not in files:
            continue
        seen = set()
        for name, code, labels, peak in sass.sections(blobs[ext].decode()):
            if name is None and len(sections) == 1:
                name = next(iter(sections))
            if name in seen:
                raise ValueError(f"{files[ext]}: ambiguous function: {name}")
            seen.add(name)
            if "cubin" in blobs and name not in sections:
                raise ValueError(f"{files[ext]}: function not in cubin: {name}")
            entry = sections.setdefault(name or "<anonymous>", {"resources": {}})
            if "instructions" not in entry:
                _sass(code, labels, name, entry)
            if peak is not None:
                entry["resources"]["peak_live"] = peak
        if not seen:
            raise ValueError(f"no SASS instructions parsed: {files[ext]}")
    if "usage" in files:
        fields = {
            "REG": "registers",
            "STACK": "stack_bytes",
            "SHARED": "static_smem",
            "LOCAL": "local_bytes",
        }
        for name, line in re.findall(r"Function\s+(\S+):\s*([^\n]+)", blobs["usage"].decode()):
            if name in sections:
                sections[name]["resources"].update(
                    {
                        fields[k]: int(v)
                        for k, v in re.findall(r"(REG|STACK|SHARED|LOCAL):(\d+)", line)
                    }
                )
    result["sections"] = sections
    return result


def _collect(path):
    groups = defaultdict(dict)
    for file in sorted(path.rglob("*")) if path.is_dir() else [path]:
        ext = file.suffix[1:]
        if ext not in ("cubin", "ptx", "sass", "live", "usage") or not file.is_file():
            continue
        # CuTe 4.9 adds an architecture suffix to cubin and PTX but not SASS.
        key = str(file.relative_to(path).with_suffix("")) if path.is_dir() else file.stem
        key = re.sub(r"\.sm_\d+[af]?$", "", key)
        if ext in groups[key]:
            raise ValueError(f"ambiguous {key}.{ext}: split architectures into separate dirs")
        groups[key][ext] = file
    cases = {key: _index(files) for key, files in groups.items() if files.keys() - {"usage"}}
    if not cases:
        raise ValueError(f"no kernel artifacts in {path}")
    return {"schema": 1, "cases": cases}


def snapshot(path, *, case=None):
    """Read an existing manifest or collect artifacts by relative path, not mtime."""
    path = Path(path)
    manifest = path / "snapshot.json" if path.is_dir() else path
    if manifest.suffix == ".json" and manifest.is_file():
        data = json.loads(manifest.read_text())
        if data.get("schema") != 1 or not data.get("cases"):
            raise ValueError(f"not a qk snapshot: {manifest}")
    else:
        data = _collect(path)
    if case:
        cases = data["cases"]
        if len(cases) != 1:
            raise ValueError(f"expected one kernel dump for {case}, found {len(cases)}")
        data["cases"] = {case: next(iter(cases.values()))}
        for job in data.get("jobs", []):
            job["cases"] = [case]
    return data
