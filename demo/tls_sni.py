"""
demo/tls_sni.py
TLS ClientHello parser for the REFERENCE label only (docs/demo_design.md section 4). The SNI it returns goes to
FlowMeta.reference_sni; it never reaches FlowRecord or the models (rule F0, demo/tests/test_leakage.py).

looks_like_client_hello(payload) -> True if the bytes start a TLS handshake record holding a ClientHello
client_hello_length(payload)     -> bytes of TCP payload the ClientHello occupies (TLS record headers included),
                                    or None if it cannot be known yet
parse_client_hello(buf)          -> ClientHelloInfo(status, sni, ech):
                                    status "ok" | "need_more" (buffer ends inside the ClientHello) | "invalid"
A ClientHello may span several TCP segments (post-quantum key shares make it ~1.8 kB) and, rarely, several TLS
records; demo/capture.py reassembles the client's first payload bytes and calls parse_client_hello on them.
With ECH (extension 0xfe0d) the visible SNI is the outer "public name", not the real site; ech=True flags this.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

TLS_HANDSHAKE = 0x16
HS_CLIENT_HELLO = 0x01
EXT_SERVER_NAME = 0x0000
EXT_ECH = 0xFE0D
MAX_CLIENT_HELLO = 1 << 16     # sanity bound on the handshake message length


@dataclass(frozen=True)
class ClientHelloInfo:
    status: str                 # "ok" | "need_more" | "invalid"
    sni: Optional[str] = None
    ech: bool = False


def looks_like_client_hello(p: bytes) -> bool:
    # record: type 0x16, legacy version 0x03 0x00-0x04, length; first handshake byte 0x01 (ClientHello)
    return len(p) >= 6 and p[0] == TLS_HANDSHAKE and p[1] == 0x03 and p[2] <= 0x04 and p[5] == HS_CLIENT_HELLO


def _handshake(buf: bytes):
    """Concatenate handshake fragments over consecutive TLS handshake records.
    Returns (status, handshake_message_bytes or None, payload_bytes_used or None)."""
    msg = b""
    need = None
    i = 0
    while True:
        if need is not None and len(msg) >= need:
            return "ok", msg[:need], i
        if i + 5 > len(buf):
            return "need_more", None, None
        if buf[i] != TLS_HANDSHAKE or buf[i + 1] != 0x03:
            return "invalid", None, None
        rec_len = int.from_bytes(buf[i + 3:i + 5], "big")
        if rec_len == 0 or rec_len > (1 << 14) + 2048:
            return "invalid", None, None
        frag = buf[i + 5:i + 5 + rec_len]
        msg += frag
        if need is None and len(msg) >= 4:
            if msg[0] != HS_CLIENT_HELLO:
                return "invalid", None, None
            need = 4 + int.from_bytes(msg[1:4], "big")
            if need > MAX_CLIENT_HELLO:
                return "invalid", None, None
        if len(frag) < rec_len:
            return "need_more", None, None
        i += 5 + rec_len


def client_hello_length(buf: bytes) -> Optional[int]:
    """Bytes of TCP payload covered by the TLS records that carry the ClientHello (None until known)."""
    status, _msg, used = _handshake(buf)
    return used if status == "ok" else None


def parse_client_hello(buf: bytes) -> ClientHelloInfo:
    status, msg, _used = _handshake(buf)
    if status != "ok":
        return ClientHelloInfo(status)
    try:
        return _parse_body(msg[4:])
    except (IndexError, ValueError):
        return ClientHelloInfo("invalid")


def _parse_body(b: bytes) -> ClientHelloInfo:
    i = 2 + 32                                        # legacy_version, random
    i += 1 + b[i]                                     # session_id
    i += 2 + int.from_bytes(b[i:i + 2], "big")        # cipher_suites
    i += 1 + b[i]                                     # compression_methods
    if i == len(b):
        return ClientHelloInfo("ok")                  # no extensions -> no SNI
    end = i + 2 + int.from_bytes(b[i:i + 2], "big")
    if end > len(b):
        raise ValueError("extensions overrun")
    i += 2
    sni, ech = None, False
    while i + 4 <= end:
        etype = int.from_bytes(b[i:i + 2], "big")
        elen = int.from_bytes(b[i + 2:i + 4], "big")
        body = b[i + 4:i + 4 + elen]
        if len(body) != elen:
            raise ValueError("extension overrun")
        if etype == EXT_ECH:
            ech = True
        elif etype == EXT_SERVER_NAME and sni is None:
            sni = _server_name(body)
        i += 4 + elen
    return ClientHelloInfo("ok", sni=sni, ech=ech)


def _server_name(body: bytes) -> Optional[str]:
    j, end = 2, 2 + int.from_bytes(body[0:2], "big")
    while j + 3 <= min(end, len(body)):
        ntype, nlen = body[j], int.from_bytes(body[j + 1:j + 3], "big")
        name = body[j + 3:j + 3 + nlen]
        if ntype == 0 and len(name) == nlen and nlen > 0:
            try:
                host = name.decode("ascii")
            except UnicodeDecodeError:
                return None
            return host.rstrip(".").lower() or None
        j += 3 + nlen
    return None
