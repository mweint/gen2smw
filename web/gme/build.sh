#!/bin/sh
# Builds gme.wasm from a checkout of https://github.com/libgme/game-music-emu (579fc3b).
# Needs uv, which fetches the Zig compiler: sh build.sh path/to/game-music-emu
set -e
cd "$(dirname "$0")"
gme="$1/gme"

sources="Blip_Buffer.cpp Classic_Emu.cpp Data_Reader.cpp Dual_Resampler.cpp Effects_Buffer.cpp
    Fir_Resampler.cpp gme.cpp Gme_File.cpp M3u_Playlist.cpp Multi_Buffer.cpp Music_Emu.cpp
    Ym2413_Emu.cpp Sms_Apu.cpp Vgm_Emu.cpp Vgm_Emu_Impl.cpp"

# shellcheck disable=SC2086  # the list has to be split
uv run --no-project --with ziglang==0.17.1 python -m ziglang c++ \
    -target wasm32-wasi -mexec-model=reactor -O3 -s -fno-exceptions -fno-rtti \
    -DVGM_YM2612_NUKED -DGME_TYPE_LIST=gme_vgm_type -DBLARGG_LITTLE_ENDIAN=1 -I"$gme" \
    -Wl,--export=render -Wl,--export=voices -Wl,--export=malloc -Wl,--export=free \
    -o gme.wasm render.cpp voices.cpp $(printf "$gme/%s " $sources)
