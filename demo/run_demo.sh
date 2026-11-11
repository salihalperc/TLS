#!/usr/bin/env bash
# demo/run_demo.sh - start the LIVE demo (docs/demo_design.md sections 4, 12).
#
#   ./demo/run_demo.sh [--iface en0] [--sudo-capture] [--check-only] [--port 8000]
#
# 1. refuses to run as root (the web server must not be root)
# 2. checks for Wireshark's dumpcap (capture) and tshark (parity test only)
# 3. checks capture permission on the interface BEFORE starting anything; on failure prints the exact fix and exits 2
#      default:         dumpcap opens /dev/bpf* through ChmodBPF group access (no root at all)
#      --sudo-capture:  asks for your sudo password once (sudo -v); only dumpcap then runs as root (sudo -n dumpcap)
# 4. starts the server as you: venv/bin/python -m demo.server --mode live; it starts `python -m demo.capture live`
#    as a child, which reads dumpcap's pipe, keeps metadata + SNI only, and writes nothing to disk.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/venv/bin/python"
IFACE=""
SUDO_CAPTURE=0
CHECK_ONLY=0
PORT_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --iface) IFACE="$2"; shift 2 ;;
    --sudo-capture) SUDO_CAPTURE=1; shift ;;
    --check-only) CHECK_ONLY=1; shift ;;
    --port) PORT_ARGS=(--port "$2"); shift 2 ;;
    -h|--help) sed -n '2,13p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 64 ;;
  esac
done

if [[ "$(id -u)" -eq 0 ]]; then
  echo "Do not run run_demo.sh with sudo: the web server must not be root." >&2
  echo "Run it as yourself; if capture permission is missing, use:  ./demo/run_demo.sh --sudo-capture" >&2
  exit 2
fi
if [[ ! -x "$PY" ]]; then
  echo "venv not found at $ROOT/venv (expected $PY)." >&2
  exit 2
fi
cd "$ROOT"
if [[ -z "$IFACE" ]]; then
  IFACE="$("$PY" -c 'import yaml; print(yaml.safe_load(open("demo/config.yaml"))["capture"]["iface"])')"
fi

CAP_ARGS=(--iface "$IFACE")
if [[ "$SUDO_CAPTURE" -eq 1 ]]; then
  echo "--sudo-capture: sudo will ask for your password once; only dumpcap runs as root."
  sudo -v
  CAP_ARGS+=(--sudo)
fi

# Permission check (exit 2 + exact fix on failure). Also reports whether dumpcap / tshark were found.
if ! "$PY" -m demo.capture check "${CAP_ARGS[@]}"; then
  echo >&2
  echo "Capture check failed: apply the fix above, then run ./demo/run_demo.sh again." >&2
  exit 2
fi

cat <<'EOF'

Before browsing: QUIC must be off, or Google/YouTube traffic goes over UDP 443 and never reaches the model.
  Chrome:  chrome://flags/#enable-quic -> Disabled, relaunch
           (or a clean profile: open -na "Google Chrome" --args --user-data-dir=/tmp/tls-demo-profile --disable-quic)
  Firefox: about:config -> network.http.http3.enable = false
EOF

if [[ "$CHECK_ONLY" -eq 1 ]]; then
  exit 0
fi

SERVER_ARGS=(--mode live --iface "$IFACE" "${PORT_ARGS[@]+"${PORT_ARGS[@]}"}")
if [[ "$SUDO_CAPTURE" -eq 1 ]]; then
  SERVER_ARGS+=(--sudo-capture)
  # keep the sudo timestamp fresh while the demo runs (dumpcap is started with sudo -n)
  ( while sleep 60; do sudo -n -v 2>/dev/null || exit; done ) &
  KEEPALIVE=$!
  trap 'kill "$KEEPALIVE" 2>/dev/null || true' EXIT
fi
echo "Starting server: http://127.0.0.1:${PORT_ARGS[1]:-8000}  (Ctrl-C stops capture and server)"
"$PY" -m demo.server "${SERVER_ARGS[@]}"
