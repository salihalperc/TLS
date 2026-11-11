"""Synthetic pcap / pcapng frames for the capture tests (no real traffic). Checksums are left at 0: neither
demo/capture.py nor tshark (default settings) validates them."""
import socket
import struct

CANARY = b"PAYLOAD-MUST-NOT-REACH-DISK"


def client_hello(sni, pad_to=0, ech=False, early_data=b""):
    """TLS 1.3-style ClientHello record carrying sni (None = no server_name extension); pad_to pads the extension
    block (padding extension 21) so the hello spans several TCP segments; early_data is appended after the
    record (stands in for 0-RTT data that must be trimmed)."""
    exts = b""
    exts += struct.pack(">HH", 0x0a0a, 0)                                       # GREASE, empty
    if sni is not None:
        name = sni.encode()
        sn = struct.pack(">BH", 0, len(name)) + name
        exts += struct.pack(">HHH", 0, len(sn) + 2, len(sn)) + sn
    if ech:
        exts += struct.pack(">HH", 0xFE0D, 4) + b"\x00\x01\x02\x03"
    exts += struct.pack(">HH", 43, 3) + b"\x02\x03\x04"                         # supported_versions
    body = b"\x03\x03" + bytes(32) + b"\x20" + bytes(32) + struct.pack(">H", 4) + b"\x13\x01\x13\x02" + b"\x01\x00"
    base = len(body) + 2 + len(exts) + 4
    if pad_to > base + 4:
        exts += struct.pack(">HH", 21, pad_to - base - 4) + bytes(pad_to - base - 4)
    body += struct.pack(">H", len(exts)) + exts
    hs = b"\x01" + len(body).to_bytes(3, "big") + body
    return b"\x16\x03\x01" + struct.pack(">H", len(hs)) + hs + early_data


def tcp_frame(src, sport, dst, dport, seq, flags="A", payload=b"", v6=False, vlan=False):
    fl = sum({"F": 1, "S": 2, "R": 4, "P": 8, "A": 16}[c] for c in flags)
    tcp = struct.pack(">HHIIBBHHH", sport, dport, seq, 0, (5 << 4), fl, 65535, 0, 0) + payload
    if v6:
        ip = struct.pack(">IHBB", 6 << 28, len(tcp), 6, 64) + socket.inet_pton(socket.AF_INET6, src) + \
            socket.inet_pton(socket.AF_INET6, dst)
        et = 0x86DD
    else:
        ip = struct.pack(">BBHHHBBH", 0x45, 0, 20 + len(tcp), 0, 0x4000, 64, 6, 0) + socket.inet_aton(src) + \
            socket.inet_aton(dst)
        et = 0x0800
    eth = b"\x02" * 6 + b"\x04" * 6 + ((struct.pack(">HH", 0x8100, 7)) if vlan else b"") + struct.pack(">H", et)
    return eth + ip + tcp


def write_pcap(path, frames):
    """frames: list of (ts_us, bytes). Ethernet, µs, full frames."""
    with open(path, "wb") as f:
        f.write(struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 262144, 1))
        for ts, d in frames:
            f.write(struct.pack("<IIII", ts // 1_000_000, ts % 1_000_000, len(d), len(d)) + d)


def write_pcapng(path, frames, tsresol_ns=True):
    def block(t, body):
        body += bytes((-len(body)) % 4)
        n = len(body) + 12
        return struct.pack("<II", t, n) + body + struct.pack("<I", n)
    out = block(0x0A0D0D0A, struct.pack("<IHHq", 0x1A2B3C4D, 1, 0, -1))
    opts = (struct.pack("<HHB", 9, 1, 9) + b"\x00\x00\x00" + struct.pack("<HH", 0, 0)) if tsresol_ns else b""
    out += block(1, struct.pack("<HHI", 1, 0, 262144) + opts)
    for ts, d in frames:
        t = ts * 1000 if tsresol_ns else ts
        out += block(6, struct.pack("<IIIII", 0, t >> 32, t & 0xFFFFFFFF, len(d), len(d)) + d)
    with open(path, "wb") as f:
        f.write(out)


class FlowBuilder:
    """Builds the frames of one TCP connection with consistent sequence numbers."""

    def __init__(self, client, server, t0_us, v6=False, vlan=False):
        self.c, self.s, self.t, self.v6, self.vlan = client, server, t0_us, v6, vlan
        self.seq = {True: 1000, False: 5000}
        self.frames = []

    def pkt(self, dt_us, from_client, flags="A", payload=b""):
        self.t += dt_us
        a, b = (self.c, self.s) if from_client else (self.s, self.c)
        self.frames.append((self.t, tcp_frame(a[0], a[1], b[0], b[1], self.seq[from_client], flags, payload,
                                              self.v6, self.vlan)))
        self.seq[from_client] = (self.seq[from_client] + len(payload) + (1 if "S" in flags or "F" in flags else 0)) \
            & 0xFFFFFFFF
        return self

    def handshake(self):
        return self.pkt(0, True, "S").pkt(800, False, "SA").pkt(300, True, "A")

    def hello(self, data, mss=1448, dt_us=200):
        for i in range(0, len(data), mss):
            self.pkt(dt_us if i == 0 else 10, True, "PA", data[i:i + mss])
        return self


T0 = 1_762_900_000_123_457      # epoch µs, deliberately not on a whole ms


def scenario():
    """Synthetic traffic covering the cases the parity test must get right. Returns (frames sorted by time, expected)
    where expected maps a flow name to its client endpoint, SNI and payload (ts_us, from_client, size) list."""
    flows, exp = [], {}
    # A: IPv4, split ClientHello (SNI in segment 2), 40 payload packets (> 30), sub-ms gaps around rounding
    #    boundaries, pure ACKs, one retransmission, FIN/FIN
    a = FlowBuilder(("192.0.2.20", 51000), ("198.51.100.1", 443), T0).handshake()
    a.hello(client_hello("www.youtube.com", pad_to=1800))
    gaps = [499, 500, 501, 999, 1000, 1001, 1499, 1500, 1501, 2999, 37, 120_400]
    for k in range(38):
        fc = k % 4 == 0
        a.pkt(gaps[k % len(gaps)], fc, "PA", (CANARY * 60)[:100 + 37 * k % 1300])
        if k % 5 == 0:
            a.pkt(13, not fc, "A")
    a.frames.append((a.t + 7, a.frames[-1][1]))          # retransmitted segment (same seq), counts as payload
    a.t += 7
    a.pkt(400, True, "FA").pkt(300, False, "FA").pkt(100, True, "A")
    flows.append(a)
    exp["A"] = dict(client=a.c, sni="www.youtube.com", fin=True)
    # B: IPv6, single-segment ClientHello, 9 payload packets, RST from the server, then late server data
    b = FlowBuilder(("2001:db8::20", 52000), ("2001:db8::443", 443), T0 + 3_000, v6=True).handshake()
    b.hello(client_hello("github.com"))
    for k in range(8):
        b.pkt(1700 + k, k % 2 == 1, "PA", CANARY * (k + 1))
    b.pkt(50, False, "RA")
    b.pkt(80, False, "PA", CANARY * 2)                    # in-flight data after the RST: a new flow for us
    flows.append(b)
    exp["B"] = dict(client=b.c, sni="github.com", rst=True)
    # C: VLAN-tagged, no SYN and no ClientHello seen (started before the capture): client by the port rule
    c = FlowBuilder(("192.0.2.20", 53000), ("198.51.100.2", 443), T0 + 5_000, vlan=True)
    for k in range(6):
        c.pkt(2_500, k % 3 == 0, "PA", CANARY * 3)
    flows.append(c)
    exp["C"] = dict(client=c.c, sni=None)
    # D: ClientHello followed by "0-RTT early data" in the same segment: trimming must cut after the hello
    d = FlowBuilder(("192.0.2.20", 54000), ("198.51.100.3", 443), T0 + 7_000).handshake()
    d.pkt(200, True, "PA", client_hello("cdn.example.org", early_data=CANARY))
    d.pkt(900, False, "PA", CANARY * 4).pkt(5, True, "FA").pkt(5, False, "FA")
    flows.append(d)
    exp["D"] = dict(client=d.c, sni="cdn.example.org", fin=True)
    frames = sorted((fr for f in flows for fr in f.frames), key=lambda x: x[0])
    return frames, exp
