#!/usr/bin/env bash
set -e
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN="$DIR/binaries/gehihi_edge_ai_2026_merged.bin"
PORT_ARGS=()
if [ -n "$1" ]; then
    PORT_ARGS=(-p "$1")
fi
echo "==> Dang tu dong tim ESP32-S3 va nap $BIN vao 0x0..."
if command -v esptool.py >/dev/null 2>&1; then
    esptool.py --chip esp32s3 "${PORT_ARGS[@]}" -b 460800 --before=default_reset --after=hard_reset write_flash 0x0 "$BIN"
else
    python3 -m esptool --chip esp32s3 "${PORT_ARGS[@]}" -b 460800 --before=default_reset --after=hard_reset write_flash 0x0 "$BIN"
fi
echo "==> HOAN TAT! Ket noi Wi-Fi: GEHIHI-EDGE (Pass: Gehihi2026!) -> http://192.168.4.1/"
