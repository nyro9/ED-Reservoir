"""Read CIFAR10-DVS event files into x, y, t, p arrays, also straight from zips.

AEDAT 4.0: IOHE flatbuffer header, then LZ4-compressed EVTS packets of 16-byte
events {int64 t, int16 x, int16 y, bool on}, stored rotated (x' = y, y' = 127 - x).
AEDAT 2.0: '#' header lines, then big-endian uint32 [address, timestamp] pairs.
See docs/library/aedat_loader.md.
"""

import io
import os
import struct
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np

CLASS_NAMES = ("airplane", "automobile", "bird", "cat", "deer",
               "dog", "frog", "horse", "ship", "truck")
EXTENSIONS = (".aedat", ".aedat4")
ZIP_SEP = "::"

# AEDAT4 event struct (16 bytes): int64 t, int16 x, int16 y, bool on, 3 pad bytes
_EV4 = np.dtype([("t", "<i8"), ("x", "<i2"), ("y", "<i2"), ("on", "u1"), ("_pad", "V3")])
_COMPRESSION = {0: "NONE", 1: "LZ4", 2: "LZ4_HIGH", 3: "ZSTD", 4: "ZSTD_HIGH"}


def _fb_table(buf, table_pos):
    """Return (table_pos, list of field offsets) for a flatbuffer table."""
    vt = table_pos - struct.unpack_from("<i", buf, table_pos)[0]
    vt_size = struct.unpack_from("<H", buf, vt)[0]
    fields = [struct.unpack_from("<H", buf, vt + 4 + 2 * i)[0] for i in range((vt_size - 4) // 2)]
    return table_pos, fields


def _fb_field(fields, i):
    return fields[i] if i < len(fields) else 0


def _decompress(payload, compression):
    if compression == 0:
        return payload
    if compression in (1, 2):
        import lz4.frame
        return lz4.frame.decompress(payload)
    if compression in (3, 4):
        import zstandard
        return zstandard.ZstdDecompressor().decompress(payload)
    raise ValueError(f"unknown AEDAT4 compression {compression}")


def parse_aedat4(raw: bytes, apply_cifar10dvs_remap: bool = True) -> dict:
    """Decode an AEDAT 4.0 file.

    apply_cifar10dvs_remap: the .aedat4 release is stored rotated 90 deg clockwise.
    x' = y, y' = 127 - x  rotates it back (decided visually on 10 airplanes,
    2026-11-09: planes level, tail fin up). Accuracy does not depend on this.
    """
    if not raw.startswith(b"#!AER-DAT4.0"):
        raise ValueError("not an AEDAT 4.0 file")
    pos = raw.index(b"\n") + 1
    hsize = struct.unpack_from("<i", raw, pos)[0]
    hdr = raw[pos + 4: pos + 4 + hsize]
    root = struct.unpack_from("<I", hdr, 0)[0]
    _, f = _fb_table(hdr, root)
    compression = struct.unpack_from("<i", hdr, root + f[0])[0] if _fb_field(f, 0) else 0
    data_table = struct.unpack_from("<q", hdr, root + f[1])[0] if _fb_field(f, 1) else -1

    pos = pos + 4 + hsize
    end = data_table if data_table > 0 else len(raw)
    parts = []
    while pos + 8 <= end:
        _stream, size = struct.unpack_from("<ii", raw, pos)
        payload = raw[pos + 8: pos + 8 + size]
        pos += 8 + size
        buf = _decompress(payload, compression)[4:]          # drop flatbuffer size prefix
        if buf[4:8] != b"EVTS":                               # skip frames, IMU, triggers...
            continue
        table, f = _fb_table(buf, struct.unpack_from("<I", buf, 0)[0])
        fpos = table + f[0]
        vec = fpos + struct.unpack_from("<I", buf, fpos)[0]
        n = struct.unpack_from("<I", buf, vec)[0]
        parts.append(np.frombuffer(buf, _EV4, count=n, offset=vec + 4))
    if not parts:
        raise ValueError("AEDAT4 file contains no event packets")
    ev = np.concatenate(parts)
    x, y = ev["x"].astype(np.int64), ev["y"].astype(np.int64)
    if apply_cifar10dvs_remap:
        x, y = y, 127 - x
    return {"x": x, "y": y, "t": ev["t"].astype(np.float64), "p": ev["on"].astype(np.int64)}


def _header_length(raw: bytes) -> int:
    pos = 0
    while pos < len(raw) and raw[pos:pos + 1] == b"#":
        nl = raw.find(b"\n", pos)
        if nl == -1:
            return len(raw)
        pos = nl + 1
    return pos


def parse_aedat2(raw: bytes, apply_cifar10dvs_remap: bool = True) -> dict:
    body = raw[_header_length(raw):]
    body = body[: len(body) - (len(body) % 8)]
    data = np.frombuffer(body, dtype=">u4")
    addr = data[0::2].astype(np.int64)
    ts = data[1::2].astype(np.float64)
    x = (addr & 0x00FE) >> 1
    y = (addr & 0x7F00) >> 8
    p = addr & 0x0001
    if apply_cifar10dvs_remap:
        x, y, p = 127 - y, 127 - x, 1 - p
    return {"x": x, "y": y, "t": ts, "p": p}


@lru_cache(maxsize=16)
def _open_zip_in_process(path: str, pid: int) -> zipfile.ZipFile:
    return zipfile.ZipFile(path)


def _open_zip(path: str) -> zipfile.ZipFile:
    # one handle per PROCESS: forked workers must not share a file position
    return _open_zip_in_process(path, os.getpid())


def read_bytes(ref) -> bytes:
    ref = str(ref)
    if ZIP_SEP in ref:
        archive, member = ref.split(ZIP_SEP, 1)
        return _open_zip(archive).read(member)
    return Path(ref).read_bytes()


def load_aedat(ref, apply_cifar10dvs_remap: bool = True) -> dict:
    """Load one sample (file path or 'archive.zip::member') -> {'x','y','t','p'}.

    Format is detected from the header. Events are returned time-sorted,
    t in microseconds, p in {0 = OFF, 1 = ON}.
    """
    raw = read_bytes(ref)
    if raw.startswith(b"#!AER-DAT4"):
        ev = parse_aedat4(raw, apply_cifar10dvs_remap)
    else:
        ev = parse_aedat2(raw, apply_cifar10dvs_remap)
    t = ev["t"]
    if t.size > 1 and np.any(np.diff(t) < 0):
        order = np.argsort(t, kind="stable")
        ev = {k: v[order] for k, v in ev.items()}
    return ev


def _class_of(ref: str) -> str:
    member = ref.split(ZIP_SEP, 1)[-1]
    parent = Path(member).parent.name
    if not parent and ZIP_SEP in ref:                       # files at zip root -> zip name
        parent = Path(ref.split(ZIP_SEP, 1)[0]).stem
    return parent.lower()


def find_dataset(root, max_per_class=None, seed=0):
    """Locate samples under `root` and label them by class folder.

    Accepts any mix of:
        root/airplane/*.aedat4          (extracted folders)
        root/airplane.zip               (zips containing airplane/*.aedat4)
        root = path/to/airplane.zip     (a single zip)
    Returns (list_of_refs, int_labels, class_names_found).
    """
    root = Path(root)
    refs, zips = [], []
    if root.suffix == ".zip":
        zips = [root]
    elif root.is_dir():
        files = _walk_files(root)
        refs += [str(f) for f in files if f.suffix in EXTENSIONS]
        zips = [f for f in files if f.suffix == ".zip"]
    for z in zips:
        if z.name.startswith("._"):                        # macOS resource-fork junk on FAT drives
            continue
        for m in _open_zip(str(z)).namelist():
            if m.endswith(EXTENSIONS) and not Path(m).name.startswith("._"):
                refs.append(f"{z}{ZIP_SEP}{m}")
    if not refs:
        raise FileNotFoundError(f"no .aedat/.aedat4 files (or zips of them) under {root}")

    by_class = {}
    for r in refs:
        by_class.setdefault(_class_of(r), []).append(r)
    names = [c for c in CLASS_NAMES if c in by_class] + \
            sorted(c for c in by_class if c not in CLASS_NAMES)

    rng = np.random.default_rng(seed)
    out, labels = [], []
    for label, name in enumerate(names):
        rs = sorted(by_class[name], key=_natural_key)
        if max_per_class is not None and len(rs) > max_per_class:
            rs = [rs[i] for i in sorted(rng.choice(len(rs), max_per_class, replace=False))]
        out.extend(rs)
        labels.extend([label] * len(rs))
    return out, np.asarray(labels), names


_SKIP_DIRS = {"System Volume Information", "LOST.DIR", "$RECYCLE.BIN", "__pycache__", ".venv", "results"}


def _walk_files(root: Path):
    """All files under root, skipping hidden/system folders and app bundles
    (USB drives carry .Spotlight-V100, .fseventsd, ... that may be unreadable)."""
    out = []
    for dirpath, dirnames, filenames in os.walk(root, onerror=lambda e: None):
        dirnames[:] = sorted(d for d in dirnames
                             if not d.startswith(".") and not d.endswith(".app") and d not in _SKIP_DIRS)
        out += [Path(dirpath) / f for f in sorted(filenames) if not f.startswith(".")]
    return out


def _natural_key(ref: str):
    stem = Path(ref.split(ZIP_SEP, 1)[-1]).stem
    num = stem.rsplit("_", 1)[-1]
    return (stem.rsplit("_", 1)[0], int(num) if num.isdigit() else 0, stem)


def ref_name(ref) -> str:
    """Short display name for a file reference."""
    return Path(str(ref).split(ZIP_SEP, 1)[-1]).name


def write_aedat(path, x, y, t, p):
    """Write AEDAT 2.0 in the CIFAR10-DVS layout (inverse of parse_aedat2)."""
    x = np.asarray(x, np.int64); y = np.asarray(y, np.int64); p = np.asarray(p, np.int64)
    x_raw, y_raw, p_raw = 127 - y, 127 - x, 1 - p
    addr = ((y_raw & 0x7F) << 8) | ((x_raw & 0x7F) << 1) | (p_raw & 1)
    body = np.empty(2 * len(addr), dtype=">u4")
    body[0::2] = addr
    body[1::2] = np.asarray(t, np.int64)
    Path(path).write_bytes(b"#!AER-DAT2.0\r\n# synthetic test file\r\n" + body.tobytes())


def write_aedat4(path, x, y, t, p, events_per_packet=5000):
    """Write a minimal uncompressed AEDAT 4.0 file (inverse of parse_aedat4). Tests only."""
    ev = np.zeros(len(t), _EV4)
    ev["t"], ev["x"], ev["y"], ev["on"] = t, x, y, p
    # IOHeader with no fields set -> defaults: compression NONE, no data table
    hdr = struct.pack("<I", 12) + b"IOHE" + struct.pack("<HH", 4, 4) + struct.pack("<i", 4)
    out = io.BytesIO()
    out.write(b"#!AER-DAT4.0\r\n" + struct.pack("<i", len(hdr)) + hdr)
    for s in range(0, len(ev), events_per_packet):
        chunk = ev[s:s + events_per_packet]
        # root@0 -> table@16; ident@4; vtable@8 [6,8,4]; table soffset=8; field uoffset -> vector@24
        fb = bytearray(32)
        struct.pack_into("<I", fb, 0, 16)
        fb[4:8] = b"EVTS"
        struct.pack_into("<HHH", fb, 8, 6, 8, 4)
        struct.pack_into("<i", fb, 16, 8)
        struct.pack_into("<I", fb, 20, 8)               # 20 + 8 = 28 -> vector length
        struct.pack_into("<I", fb, 28, len(chunk))      # data starts at 32 (8-aligned)
        fb = bytes(fb[:32]) + chunk.tobytes()
        payload = struct.pack("<I", len(fb)) + fb       # size prefix
        out.write(struct.pack("<ii", 0, len(payload)) + payload)
    Path(path).write_bytes(out.getvalue())
