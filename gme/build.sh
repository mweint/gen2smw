#!/bin/sh
# Build gme.wasm from a checkout of https://github.com/libgme/game-music-emu (579fc3b).
# Needs uv, which fetches the Zig compiler: sh build.sh path/to/game-music-emu
set -e
cd "$(dirname "$0")"
src="$1/gme"
uv run --no-project --with ziglang==0.17.1 python -m ziglang c++ -target wasm32-wasi -mexec-model=reactor -O3 -s \
    -fno-exceptions -fno-rtti -DVGM_YM2612_NUKED -DGME_TYPE_LIST=gme_vgm_type -DBLARGG_LITTLE_ENDIAN=1 -I"$src" \
    -Wl,--export=render -Wl,--export=malloc -Wl,--export=free -o gme.wasm render.cpp \
    "$src"/Blip_Buffer.cpp "$src"/Classic_Emu.cpp "$src"/Data_Reader.cpp "$src"/Dual_Resampler.cpp \
    "$src"/Effects_Buffer.cpp "$src"/Fir_Resampler.cpp "$src"/gme.cpp "$src"/Gme_File.cpp "$src"/M3u_Playlist.cpp \
    "$src"/Multi_Buffer.cpp "$src"/Music_Emu.cpp "$src"/Ym2413_Emu.cpp "$src"/Ym2612_Nuked.cpp "$src"/Sms_Apu.cpp "$src"/Vgm_Emu.cpp \
    "$src"/Vgm_Emu_Impl.cpp
