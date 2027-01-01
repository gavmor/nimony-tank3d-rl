// Thin C-ABI wrapper over miniaudio's built-in high-level `ma_engine` 3D spatializer.
// Delegates all mixing, resampling, 3D panning, distance attenuation, and Doppler to ma_engine;
// generates tiny in-memory PCM waveforms once at startup so no .wav files are required.

#define MINIAUDIO_IMPLEMENTATION
#define MA_NO_DECODING
#define MA_NO_ENCODING
#include "miniaudio.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>

#define SAMPLE_RATE 48000
#define CANNON_FRAMES (SAMPLE_RATE / 2)   // 0.50 s
#define IMPACT_FRAMES (SAMPLE_RATE * 3 / 4) // 0.75 s
#define ENGINE_FRAMES (SAMPLE_RATE / 2)   // 0.50 s loop
#define MAX_VOICES 8

typedef struct {
    ma_audio_buffer buf;
    ma_sound sound;
    int initialized;
} PooledSound;

typedef struct {
    ma_engine engine;
    int engineInit;
    int hasDevice;
    float cannonPcm[CANNON_FRAMES];
    float impactPcm[IMPACT_FRAMES];
    float enginePcm[ENGINE_FRAMES];
    PooledSound cannonPool[MAX_VOICES];
    PooledSound impactPool[MAX_VOICES];
    PooledSound engineLoop;
    int nextCannon;
    int nextImpact;
    uint32_t cannonCount;
    uint32_t impactCount;
} MaTankAudio;

static float fastNoise(uint32_t *s) {
    uint32_t x = *s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *s = x;
    return ((float)(x & 0xFFFF) / 32768.0f) - 1.0f;
}

static void generateOneShotWaveforms(MaTankAudio *a) {
    uint32_t rng = 0x9E3779B9u;
    float phase = 0.0f;
    for (int i = 0; i < CANNON_FRAMES; i++) {
        float t = (float)i / (float)CANNON_FRAMES;
        float env = (1.0f - t) * (1.0f - t);
        float freq = 145.0f * (1.0f - 0.74f * t) + 32.0f;
        phase += 6.2831853f * freq / (float)SAMPLE_RATE;
        float crack = (t < 0.07f) ? fastNoise(&rng) * (1.0f - t / 0.07f) : 0.0f;
        a->cannonPcm[i] = (sinf(phase) * 0.75f + crack * 0.65f) * env * 0.8f;
    }
    phase = 0.0f;
    for (int i = 0; i < IMPACT_FRAMES; i++) {
        float t = (float)i / (float)IMPACT_FRAMES;
        float env = (1.0f - t) * (1.0f - t);
        float freq = 85.0f * (1.0f - 0.60f * t) + 24.0f;
        phase += 6.2831853f * freq / (float)SAMPLE_RATE;
        a->impactPcm[i] = (sinf(phase) * 0.55f + fastNoise(&rng) * 0.55f) * env * 0.85f;
    }
    for (int i = 0; i < ENGINE_FRAMES; i++) {
        float t = (float)i / (float)SAMPLE_RATE;
        a->enginePcm[i] = (sinf(6.2831853f * 44.0f * t) * 0.55f +
                           sinf(6.2831853f * 88.0f * t) * 0.25f) * 0.14f;
    }
}

static int initPooled(ma_engine *eng, PooledSound *ps, float *pcm, ma_uint64 frames, ma_bool32 loop) {
    ma_audio_buffer_config bcfg = ma_audio_buffer_config_init(ma_format_f32, 1, frames, pcm, NULL);
    bcfg.sampleRate = SAMPLE_RATE;
    if (ma_audio_buffer_init(&bcfg, &ps->buf) != MA_SUCCESS) return 0;
    if (ma_sound_init_from_data_source(eng, &ps->buf, 0, NULL, &ps->sound) != MA_SUCCESS) {
        ma_audio_buffer_uninit(&ps->buf);
        return 0;
    }
    ma_sound_set_looping(&ps->sound, loop);
    ma_sound_set_spatialization_enabled(&ps->sound, loop ? MA_FALSE : MA_TRUE);
    ma_sound_set_min_distance(&ps->sound, 4.0f);
    ma_sound_set_max_distance(&ps->sound, 90.0f);
    ps->initialized = 1;
    return 1;
}

static void uninitPooled(PooledSound *ps) {
    if (!ps->initialized) return;
    ma_sound_uninit(&ps->sound);
    ma_audio_buffer_uninit(&ps->buf);
    ps->initialized = 0;
}

MaTankAudio *ma_tank_init(int headless) {
    MaTankAudio *a = (MaTankAudio *)calloc(1, sizeof(MaTankAudio));
    if (!a) return NULL;
    generateOneShotWaveforms(a);

    ma_engine_config cfg = ma_engine_config_init();
    cfg.channels = 2;
    cfg.sampleRate = SAMPLE_RATE;
    if (headless) {
        cfg.noDevice = MA_TRUE;
    }

    if (ma_engine_init(&cfg, &a->engine) != MA_SUCCESS) {
        // Fallback to noDevice when running on a Linux machine without PulseAudio/PipeWire/ALSA
        cfg.noDevice = MA_TRUE;
        if (ma_engine_init(&cfg, &a->engine) != MA_SUCCESS) {
            free(a);
            return NULL;
        }
    }
    a->engineInit = 1;
    a->hasDevice = cfg.noDevice ? 0 : 1;

    for (int i = 0; i < MAX_VOICES; i++) {
        initPooled(&a->engine, &a->cannonPool[i], a->cannonPcm, CANNON_FRAMES, MA_FALSE);
        initPooled(&a->engine, &a->impactPool[i], a->impactPcm, IMPACT_FRAMES, MA_FALSE);
    }
    if (initPooled(&a->engine, &a->engineLoop, a->enginePcm, ENGINE_FRAMES, MA_TRUE)) {
        ma_sound_set_volume(&a->engineLoop.sound, 0.08f);
        ma_sound_start(&a->engineLoop.sound);
    }
    return a;
}

void ma_tank_shutdown(MaTankAudio *a) {
    if (!a) return;
    uninitPooled(&a->engineLoop);
    for (int i = 0; i < MAX_VOICES; i++) {
        uninitPooled(&a->cannonPool[i]);
        uninitPooled(&a->impactPool[i]);
    }
    if (a->engineInit) {
        ma_engine_uninit(&a->engine);
        a->engineInit = 0;
    }
    free(a);
}

void ma_tank_set_listener(MaTankAudio *a, float x, float y, float z, float rx, float rz) {
    if (!a || !a->engineInit) return;
    ma_engine_listener_set_position(&a->engine, 0, x, y, z);
    // Right=(rx,0,rz), Up=(0,1,0) => Forward = Up x Right = (rz, 0, -rx)
    ma_engine_listener_set_direction(&a->engine, 0, rz, 0.0f, -rx);
    ma_engine_listener_set_world_up(&a->engine, 0, 0.0f, 1.0f, 0.0f);
}

void ma_tank_play_cannon(MaTankAudio *a, float x, float y, float z) {
    if (!a || !a->engineInit) return;
    a->cannonCount++;
    PooledSound *ps = &a->cannonPool[a->nextCannon];
    a->nextCannon = (a->nextCannon + 1) % MAX_VOICES;
    if (!ps->initialized) return;
    ma_sound_set_position(&ps->sound, x, y, z);
    ma_sound_seek_to_pcm_frame(&ps->sound, 0);
    ma_sound_start(&ps->sound);
}

void ma_tank_play_impact(MaTankAudio *a, float x, float y, float z, float energy) {
    if (!a || !a->engineInit) return;
    a->impactCount++;
    PooledSound *ps = &a->impactPool[a->nextImpact];
    a->nextImpact = (a->nextImpact + 1) % MAX_VOICES;
    if (!ps->initialized) return;
    ma_sound_set_position(&ps->sound, x, y, z);
    ma_sound_set_volume(&ps->sound, energy > 0.2f ? energy : 0.2f);
    ma_sound_seek_to_pcm_frame(&ps->sound, 0);
    ma_sound_start(&ps->sound);
}

void ma_tank_set_track_slip(MaTankAudio *a, float slip, float speed) {
    if (!a || !a->engineLoop.initialized) return;
    ma_sound_set_pitch(&a->engineLoop.sound, 0.85f + speed * 0.06f);
    ma_sound_set_volume(&a->engineLoop.sound, 0.06f + slip * 0.22f + speed * 0.01f);
}

void ma_tank_get_counts(const MaTankAudio *a, uint32_t *outCannons, uint32_t *outImpacts, int *outHasDev) {
    if (!a) return;
    if (outCannons) *outCannons = a->cannonCount;
    if (outImpacts) *outImpacts = a->impactCount;
    if (outHasDev) *outHasDev = a->hasDevice;
}
