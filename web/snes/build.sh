#!/bin/sh
# Builds snes.js from https://github.com/Ersanio/solar-soundtrack (1fbc5b4).
# Run with sh build.sh from here. Only the driver and its register images go in the bundle.
set -e
cd "$(dirname "$0")"
solar=../../local/vendor/solar-soundtrack
assets="$solar/packages/spc/assets"

npx esbuild render.js --bundle --format=esm --minify --outfile=snes.js \
    --tsconfig="$solar/tsconfig.base.json" --alias:driver="$assets/driver" --loader:.bin=binary
cp "$assets/player/chip.wasm" .
cp "$solar/LICENSE" license.txt
