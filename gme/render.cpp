// The one function the page needs from libgme: play a VGM file to stereo 16-bit samples.
// build.sh turns this and libgme into gme.wasm.
#include "gme.h"

extern "C" int render(const void* file, long size, int rate, int count, short* out) {
    Music_Emu* emu = nullptr;
    if (gme_open_data(file, size, &emu, rate)) return 1;
    gme_ignore_silence(emu, 1);
    int failed = gme_start_track(emu, 0) || gme_play(emu, count, out);
    gme_delete(emu);
    return failed;
}
