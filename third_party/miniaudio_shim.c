// Minimal generic C-ABI shim over miniaudio's built-in `ma_engine` 3D spatializer.
// All higher-level invariants live in `miniaudio.nim`:
//   - Mono-only spatial buffers (`MonoPcm[N]`, baked into `.rodata` at compile time)
//   - Move-only RAII `SpatialVoice` & `VoicePool[N]` (`=copy {.error.}`, `=destroy`)
//   - World basis & rolloff distances derived from `tank3d_core` arena constants
//
// This shim exposes NO `channels` argument for voices: mono (channels = 1) is
// structurally hardcoded inside `ma_shim_voice_create_mono`.

#define MINIAUDIO_IMPLEMENTATION
#define MA_NO_DECODING
#define MA_NO_ENCODING
#include "miniaudio.h"

#include <stdint.h>
#include <stdlib.h>

typedef struct {
    ma_engine engine;
    int initialized;
    int hasDevice;
} MaEngine;

typedef struct {
    ma_audio_buffer buf;
    ma_sound sound;
    int initialized;
} MaSoundVoice;

MaEngine *ma_shim_engine_create(int headless, uint32_t sampleRate, int *outHasDevice) {
    MaEngine *e = (MaEngine *)calloc(1, sizeof(MaEngine));
    if (!e) return NULL;

    ma_engine_config cfg = ma_engine_config_init();
    cfg.channels = 2;
    cfg.sampleRate = sampleRate;
    if (headless) {
        cfg.noDevice = MA_TRUE;
    }

    if (ma_engine_init(&cfg, &e->engine) != MA_SUCCESS) {
        // Fallback to noDevice on Linux hosts without PulseAudio/PipeWire/ALSA
        cfg.noDevice = MA_TRUE;
        if (ma_engine_init(&cfg, &e->engine) != MA_SUCCESS) {
            free(e);
            return NULL;
        }
    }
    e->initialized = 1;
    e->hasDevice = cfg.noDevice ? 0 : 1;
    if (outHasDevice) *outHasDevice = e->hasDevice;
    return e;
}

void ma_shim_engine_destroy(MaEngine *e) {
    if (!e) return;
    if (e->initialized) {
        ma_engine_uninit(&e->engine);
        e->initialized = 0;
    }
    free(e);
}

void ma_shim_listener_set_position(MaEngine *e, float x, float y, float z) {
    if (!e || !e->initialized) return;
    ma_engine_listener_set_position(&e->engine, 0, x, y, z);
}

void ma_shim_listener_set_direction(MaEngine *e, float x, float y, float z) {
    if (!e || !e->initialized) return;
    ma_engine_listener_set_direction(&e->engine, 0, x, y, z);
}

void ma_shim_listener_set_world_up(MaEngine *e, float x, float y, float z) {
    if (!e || !e->initialized) return;
    ma_engine_listener_set_world_up(&e->engine, 0, x, y, z);
}

MaSoundVoice *ma_shim_voice_create_mono(
    MaEngine *e,
    const float *pcm,
    uint64_t frames,
    uint32_t sampleRate,
    int spatialized,
    int looping,
    float minDist,
    float maxDist
) {
    if (!e || !e->initialized || !pcm || frames == 0) return NULL;
    MaSoundVoice *v = (MaSoundVoice *)calloc(1, sizeof(MaSoundVoice));
    if (!v) return NULL;

    // Channels = 1 (mono) is hardcoded here; callers pass MonoPcm[N] from Nimony.
    ma_audio_buffer_config bcfg = ma_audio_buffer_config_init(
        ma_format_f32, 1, (ma_uint64)frames, (void *)pcm, NULL);
    bcfg.sampleRate = sampleRate;
    if (ma_audio_buffer_init(&bcfg, &v->buf) != MA_SUCCESS) {
        free(v);
        return NULL;
    }
    if (ma_sound_init_from_data_source(&e->engine, &v->buf, 0, NULL, &v->sound) != MA_SUCCESS) {
        ma_audio_buffer_uninit(&v->buf);
        free(v);
        return NULL;
    }
    ma_sound_set_looping(&v->sound, looping ? MA_TRUE : MA_FALSE);
    ma_sound_set_spatialization_enabled(&v->sound, spatialized ? MA_TRUE : MA_FALSE);
    if (spatialized) {
        ma_sound_set_min_distance(&v->sound, minDist);
        ma_sound_set_max_distance(&v->sound, maxDist);
    }
    v->initialized = 1;
    return v;
}

void ma_shim_voice_destroy(MaSoundVoice *v) {
    if (!v) return;
    if (v->initialized) {
        ma_sound_uninit(&v->sound);
        ma_audio_buffer_uninit(&v->buf);
        v->initialized = 0;
    }
    free(v);
}

void ma_shim_voice_seek_to_pcm_frame(MaSoundVoice *v, uint64_t frame) {
    if (!v || !v->initialized) return;
    ma_sound_seek_to_pcm_frame(&v->sound, (ma_uint64)frame);
}

void ma_shim_voice_set_position(MaSoundVoice *v, float x, float y, float z) {
    if (!v || !v->initialized) return;
    ma_sound_set_position(&v->sound, x, y, z);
}

void ma_shim_voice_set_volume(MaSoundVoice *v, float volume) {
    if (!v || !v->initialized) return;
    ma_sound_set_volume(&v->sound, volume);
}

void ma_shim_voice_set_pitch(MaSoundVoice *v, float pitch) {
    if (!v || !v->initialized) return;
    ma_sound_set_pitch(&v->sound, pitch);
}

void ma_shim_voice_start(MaSoundVoice *v) {
    if (!v || !v->initialized) return;
    ma_sound_start(&v->sound);
}
