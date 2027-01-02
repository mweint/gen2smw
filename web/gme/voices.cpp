// Plays a VGM file once and keeps every voice apart. The FM chip works out all its voices anyway, and it's what
// takes the time, so playing a song once for each voice would take that many times longer.
// It plays the files that gen2smw/reading/vgm.py writes, with libgme's chips as loud as libgme mixes them.
#include <stdint.h>
#include <string.h>
#include "Sms_Apu.h"
#include "Ym2612_Nuked.cpp"  // for OPN2_Clock, which puts out one voice after the other. build.sh leaves this one out.

using namespace Ym2612_NukedImpl;

namespace {

const int FM = 6, DRUMS = 5, SQUARES = 4;
const int FRAME = 512;   // samples that the buffers of the other sounds hold at a time
const int LATENCY = 11;  // samples that libgme puts before the FM chip's sound, which lines it up with the others
const double GAIN = 3;   // libgme's

class FmChip {
public:
    FmChip(int rate, int clock) {
        OPN2_SetChipType(ym3438_type_asic);
        OPN2_Reset(&chip, rate, clock);
    }
    void write(int port, int address, int value) {
        if ((address & 0xFC) == 0xB4) value |= 0xC0;  // both speakers
        OPN2_WriteBuffered(&chip, 2 * port, address);
        OPN2_WriteBuffered(&chip, 2 * port + 1, value);
    }
    // OPN2_GenerateResampled, but for each voice
    void play(short out[FM]) {
        for (; chip.samplecnt >= chip.rateratio; chip.samplecnt -= chip.rateratio) {
            memcpy(before, now, sizeof now);
            clock_all();
        }
        for (int voice = 0; voice < FM; voice++)
            out[voice] = 2 * ((before[voice] * (chip.rateratio - chip.samplecnt)
                               + now[voice] * chip.samplecnt) / chip.rateratio >> 1);
        chip.samplecnt += 1 << RSM_FRAC;
    }
private:
    // OPN2_Generate, but for each voice
    void clock_all() {
        static const int ORDER[FM] = {1, 5, 3, 0, 4, 2};
        memset(now, 0, sizeof now);
        for (int i = 0; i < 24; i++) {
            Bit16s sides[2];
            int voice = ORDER[chip.cycles >> 2];
            OPN2_Clock(&chip, sides);
            now[voice] += sides[0] * 11;
            for (opn2_writebuf* next; next = &chip.writebuf[chip.writebuf_cur],
                 next->port & 4 && next->time <= chip.writebuf_samplecnt;
                 chip.writebuf_cur = (chip.writebuf_cur + 1) % OPN_WRITEBUF_SIZE) {
                next->port &= 3;
                OPN2_Write(&chip, next->port, next->data);
            }
            chip.writebuf_samplecnt++;
        }
    }
    ym3438_t chip{};
    int before[FM]{}, now[FM]{};
};

int uint32(const uint8_t* p) { return p[0] | p[1] << 8 | p[2] << 16 | p[3] << 24; }

class Player {
public:
    Player(const uint8_t* file, int rate, int count, short* out)
        : fm(rate, uint32(file + 0x2C)), count(count), out(out) {
        for (Blip_Buffer& buffer : buffers) {
            buffer.set_sample_rate(rate, 1000 / 30);
            buffer.clock_rate(uint32(file + 0x0C));
        }
        square.volume(0.135 * GAIN);
        square.treble_eq(-14);
        dac.volume(0.1115 / 256 * GAIN);
        dac.treble_eq(-14);
        for (int i = 0; i < SQUARES; i++) square.osc_output(i, &buffers[1 + i]);
        square.reset();
    }
    bool play(const uint8_t* at) {
        for (int time = 0; *at != 0x66 && time < count;) {
            while (time - start >= FRAME) end_frame(FRAME);
            int clocks = buffers[0].count_clocks(time - start);
            switch (*at) {
            case 0x50:
                square.write_data(clocks, at[1]);
                at += 2;
                break;
            case 0x52: case 0x53:
                write_fm(time, clocks, *at - 0x52, at[1], at[2]);
                at += 3;
                break;
            case 0x61:
                time += at[1] | at[2] << 8;
                at += 3;
                break;
            default:
                return false;
            }
        }
        while (start < count) end_frame(count - start < FRAME ? count - start : FRAME);
        return true;
    }
private:
    void write_fm(int time, int clocks, int port, int address, int value) {
        if (port == 0 && address == 0x2A) {  // a level of a drum
            if (level >= 0) dac.offset(clocks, value - level, &buffers[0]);
            if (drums_on) level = value;
            return;
        }
        if (port == 0 && address == 0x2B) {
            drums_on = value & 0x80;
            if (!drums_on) level = -1;
        }
        play_fm(time);
        fm.write(port, address, value);
    }
    void play_fm(int until) {
        for (; played < until; played++) {
            short voices[FM];
            fm.play(voices);
            if (played + LATENCY < count)
                for (int voice = 0; voice < FM; voice++) out[voice * count + played + LATENCY] = voices[voice];
        }
    }
    void end_frame(int length) {
        play_fm(start + length);
        int clocks = buffers[0].count_clocks(length);
        square.end_frame(clocks);
        for (int i = 0; i <= SQUARES; i++) {
            short samples[FRAME], *to = out + (DRUMS + i) * count + start;
            buffers[i].end_frame(clocks);
            buffers[i].read_samples(samples, length);
            for (int n = 0; n < length; n++) to[n] += samples[n];
        }
        start += length;
    }
    FmChip fm;
    Sms_Apu square;
    Blip_Synth<blip_med_quality, 1> dac;
    Blip_Buffer buffers[1 + SQUARES];  // the drums', then the square-wave chip's voices
    int count;
    short* out;
    int start = 0, played = 0;  // of the buffers' frame, and samples of the FM chip so far
    int level = -1;  // of the drums, or -1 while they're off
    bool drums_on = false;
};

}

// `out` gets `count` mono samples of each voice, at full strength: the FM chip's six, with the drums in the last
// one, and the square-wave chip's four. Returns 1 if the file has something else in it.
extern "C" int voices(const void* file, int rate, int count, short* out) {
    const uint8_t* bytes = static_cast<const uint8_t*>(file);
    memset(out, 0, sizeof *out * (FM + SQUARES) * count);
    Player* player = new Player(bytes, rate, count, out);
    bool played = player->play(bytes + 0x40);
    delete player;
    return !played;
}
