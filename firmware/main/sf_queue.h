/*
 * Store-and-forward queue of diagnosis results.
 * Each result stays until the broker acknowledges it (MQTT QoS 1 PUBACK), so a broker
 * outage delays results instead of losing them. The queue lives in RTC slow memory
 * that is not cleared by a software or watchdog reset, protected by a CRC.
 * When full, the oldest result is dropped and counted.
 */
#pragma once
#include <stdbool.h>
#include <stdint.h>

typedef struct {
    uint32_t seq;        /* per-node sequence number, continues across resets */
    uint32_t window_id;  /* id given by the sensor, lets the test join with PC predictions */
    uint16_t boot;       /* boot counter at the time the result was produced */
    uint8_t cls;
    uint8_t _pad;
    float p[3];
    int32_t msg_id;      /* 0 = not yet published in the current connection */
} sf_entry_t;

typedef struct {
    uint32_t restored;   /* entries recovered after the last reset */
    uint32_t dropped;    /* entries lost to overflow since power-on */
    uint32_t depth;
    uint32_t max_depth;  /* largest depth since boot (shows how far the queue filled in an outage) */
} sf_stats_t;

void sf_init(void);
uint32_t sf_push(uint32_t window_id, uint16_t boot, uint8_t cls, const float p[3]);
bool sf_next_unsent(sf_entry_t *out);          /* oldest entry with msg_id == 0 */
void sf_mark_sent(uint32_t seq, int32_t msg_id);
void sf_ack(int32_t msg_id);                   /* PUBACK received: remove */
void sf_mark_all_unsent(void);                 /* connection lost: resend later */
sf_stats_t sf_stats(void);
