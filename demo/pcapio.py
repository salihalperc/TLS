"""
demo/pcapio.py
Minimal streaming pcap / pcapng reader and classic-pcap writer (no third-party dependency).

read_frames(f)  -> iterator of Frame(ts_us, linktype, data, orig_len) from a binary file object or pipe
                   (dumpcap -F pcap -w - writes classic pcap to stdout; Wireshark GUI saves pcapng; both are read).
PcapWriter      -> classic pcap, microsecond timestamps, little-endian; used by `demo.capture record` to write
                   TRIMMED frames (headers + ClientHello only; see demo/capture.py). orig_len is kept, so tshark
                   still derives tcp.len from the IP header.
Timestamps are integer microseconds (pcap µs resolution; ns pcaps are floored to µs).
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import BinaryIO, Iterator, Optional

LINKTYPE_NULL = 0        # BSD loopback / utun: 4-byte address family, host byte order
LINKTYPE_ETHERNET = 1
LINKTYPE_RAW = 101       # raw IPv4 / IPv6
DLT_RAW_BSD = 12         # some BSD writers store DLT_RAW instead of LINKTYPE_RAW
DLT_RAW_ALT = 14
LINKTYPE_LOOP = 108      # OpenBSD loopback: address family in network byte order

_PCAP_MAGIC = {b"\xd4\xc3\xb2\xa1": ("<", 1_000), b"\xa1\xb2\xc3\xd4": (">", 1_000),            # µs -> *1000 ns
               b"\x4d\x3c\xb2\xa1": ("<", 1), b"\xa1\xb2\x3c\x4d": (">", 1)}                    # ns
_PCAPNG_SHB = 0x0A0D0D0A


@dataclass(frozen=True)
class Frame:
    ts_us: int
    linktype: int
    data: bytes          # captured bytes (may be shorter than orig_len)
    orig_len: int


def _read_exact(f: BinaryIO, n: int) -> Optional[bytes]:
    buf = b""
    while len(buf) < n:
        chunk = f.read(n - len(buf))
        if not chunk:
            if buf:
                raise EOFError(f"truncated capture: wanted {n} bytes, got {len(buf)}")
            return None
        buf += chunk
    return buf


def read_frames(f: BinaryIO) -> Iterator[Frame]:
    head = _read_exact(f, 4)
    if head is None:
        return
    if head in _PCAP_MAGIC:
        yield from _read_pcap(f, head)
    elif struct.unpack("<I", head)[0] == _PCAPNG_SHB:
        yield from _read_pcapng(f, head)
    else:
        raise ValueError(f"not a pcap/pcapng stream (magic {head.hex()})")


def _read_pcap(f: BinaryIO, magic: bytes) -> Iterator[Frame]:
    e, ns_per_unit = _PCAP_MAGIC[magic]
    rest = _read_exact(f, 20)
    if rest is None:
        return
    _vmaj, _vmin, _tz, _sig, _snap, linktype = struct.unpack(e + "HHiIII", rest)
    linktype &= 0x0FFFFFFF
    while True:
        h = _read_exact(f, 16)
        if h is None:
            return
        sec, frac, incl, orig = struct.unpack(e + "IIII", h)
        data = _read_exact(f, incl) or b""
        yield Frame(ts_us=sec * 1_000_000 + (frac * ns_per_unit) // 1000, linktype=linktype, data=data, orig_len=orig)


def _read_pcapng(f: BinaryIO, first4: bytes) -> Iterator[Frame]:
    e = "<"
    ifaces = []   # (linktype, snaplen, units_per_second)
    btype_raw = first4
    while True:
        lenraw = _read_exact(f, 4)
        if lenraw is None:
            return
        btype = struct.unpack(e + "I", btype_raw)[0]
        if btype == _PCAPNG_SHB:
            bom = _read_exact(f, 4)
            e = "<" if bom == b"\x4d\x3c\x2b\x1a" else ">"
            blen = struct.unpack(e + "I", lenraw)[0]
            body = bom + (_read_exact(f, blen - 12) or b"")
            ifaces = []          # interface ids are per section
        else:
            blen = struct.unpack(e + "I", lenraw)[0]
            body = _read_exact(f, blen - 8) or b""
        body = body[:-4]         # trailing block length
        if btype == 1:           # Interface Description Block
            linktype, _res, snaplen = struct.unpack(e + "HHI", body[:8])
            ifaces.append((linktype, snaplen, _tsresol(body[8:], e)))
        elif btype == 6:         # Enhanced Packet Block
            iid, hi, lo, cap, orig = struct.unpack(e + "IIIII", body[:20])
            lt, _snap, ups = ifaces[iid]
            ts = (hi << 32) | lo
            yield Frame(ts_us=ts * 1_000_000 // ups, linktype=lt, data=body[20:20 + cap], orig_len=orig)
        elif btype == 3:         # Simple Packet Block (no timestamp; rare)
            orig = struct.unpack(e + "I", body[:4])[0]
            lt, snap, _ups = ifaces[0]
            cap = min(orig, snap) if snap else orig
            yield Frame(ts_us=0, linktype=lt, data=body[4:4 + cap], orig_len=orig)
        nxt = _read_exact(f, 4)
        if nxt is None:
            return
        btype_raw = nxt


def _tsresol(opts: bytes, e: str) -> int:
    i = 0
    while i + 4 <= len(opts):
        code, ln = struct.unpack(e + "HH", opts[i:i + 4])
        if code == 0:
            break
        if code == 9 and ln >= 1:
            v = opts[i + 4]
            return 2 ** (v & 0x7F) if v & 0x80 else 10 ** v
        i += 4 + ((ln + 3) & ~3)
    return 1_000_000


class PcapWriter:
    """Classic pcap, µs timestamps. Write only frames that were trimmed by demo.capture.Extractor."""

    def __init__(self, f: BinaryIO, linktype: int, snaplen: int):
        self.f = f
        self.linktype = linktype
        f.write(struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, snaplen, linktype))

    def write(self, ts_us: int, data: bytes, orig_len: int) -> None:
        sec, usec = divmod(ts_us, 1_000_000)
        self.f.write(struct.pack("<IIII", sec, usec, len(data), orig_len))
        self.f.write(data)
