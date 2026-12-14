/*
 * Sensor abstraction. In the emulator, samples come from scripts/virtual_sensor.py over
 * TCP; on hardware this file is replaced by an accelerometer/ADC driver that fills the
 * same frame_t. Wire format (little endian):
 *   node -> host  "HELO" u32 fs  u32 n                 once per connection
 *   host -> node  "BRG1" u32 window_id u32 n_samples f32 shaft_hz u32 flags, then n_samples f32
 *   node -> host  'A'                                    after each frame is taken
 * flags bit 0 (FRAME_WARMUP): start of a recording; reset the high-pass, filter these
 * samples and discard them (same start-up transient that the Python pipeline drops).
 */
#pragma once
#include <stdint.h>

#define FRAME_WARMUP 0x1u

typedef struct {
    uint32_t window_id;
    uint32_t n;
    float shaft_hz;
    uint32_t flags;
    float *data;
} frame_t;

/* Starts the acquisition task. Filled frames are sent to full_q; empty ones come from free_q. */
void sensor_link_start(void *free_q, void *full_q, int capacity);
