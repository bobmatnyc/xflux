#!/usr/bin/env bash
# Build packaging/desktop-app/xflux.icns from icon-1024.png using stock macOS
# tools (sips + iconutil) — no third-party rasterizer needed.
#
# Why: A macOS .icns bundle is a multi-resolution iconset (10 PNGs at fixed
#      sizes/names). `sips` already ships with macOS and can downsample the
#      1024px source to every required size; `iconutil` packs the resulting
#      .iconset directory into the final .icns. Keeping this as a committed
#      script (rather than a one-off manual step) means the .icns can be
#      regenerated deterministically after any icon-1024.png change.
# What: Creates a temporary xflux.iconset/ next to this script, populates it
#       with the 10 Apple-convention-named PNGs via sips, packs it with
#       iconutil, and removes the intermediate .iconset directory.
# Test: Run `packaging/desktop-app/make_icns.sh` then `file
#       packaging/desktop-app/xflux.icns` (expect "Mac OS X icon") and
#       `sips -g pixelWidth packaging/desktop-app/xflux.icns`.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SOURCE_PNG="$SCRIPT_DIR/icon-1024.png"
ICONSET_DIR="$SCRIPT_DIR/xflux.iconset"
OUTPUT_ICNS="$SCRIPT_DIR/xflux.icns"

if [[ ! -f "$SOURCE_PNG" ]]; then
    echo "error: $SOURCE_PNG not found — run make_icon.py first" >&2
    exit 1
fi

rm -rf "$ICONSET_DIR"
mkdir -p "$ICONSET_DIR"

# size:filename pairs per Apple's iconset naming convention.
declare -a SPECS=(
    "16:icon_16x16.png"
    "32:icon_16x16@2x.png"
    "32:icon_32x32.png"
    "64:icon_32x32@2x.png"
    "128:icon_128x128.png"
    "256:icon_128x128@2x.png"
    "256:icon_256x256.png"
    "512:icon_256x256@2x.png"
    "512:icon_512x512.png"
    "1024:icon_512x512@2x.png"
)

for spec in "${SPECS[@]}"; do
    size="${spec%%:*}"
    name="${spec##*:}"
    sips -z "$size" "$size" "$SOURCE_PNG" --out "$ICONSET_DIR/$name" >/dev/null
done

iconutil -c icns "$ICONSET_DIR" -o "$OUTPUT_ICNS"
rm -rf "$ICONSET_DIR"

echo "Wrote $OUTPUT_ICNS"
