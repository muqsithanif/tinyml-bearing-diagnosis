#include "sf_queue.h"

#include <string.h>

#include "esp_attr.h"
#include "esp_log.h"
#include "esp_rom_crc.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "sdkconfig.h"

#define N CONFIG_BEARING_QUEUE_LEN
#define MAGIC 0x53465131u  /* "SFQ1" */

typedef struct {
    uint32_t magic;
    uint32_t head;      /* index of the oldest entry */
    uint32_t count;
    uint32_t next_seq;
    uint32_t dropped;
    sf_entry_t e[N];
    uint32_t crc;
} sf_store_t;

static RTC_NOINIT_ATTR sf_store_t s;
static SemaphoreHandle_t lock;
static uint32_t restored;
static uint32_t max_depth;
static const char *TAG = "sfq";

static uint32_t crc_of(void) { return esp_rom_crc32_le(0, (const uint8_t *)&s, offsetof(sf_store_t, crc)); }
static void seal(void) { s.crc = crc_of(); }

void sf_init(void)
{
    lock = xSemaphoreCreateMutex();
    if (s.magic == MAGIC && s.crc == crc_of() && s.count <= N && s.head < N) {
        restored = s.count;
        for (uint32_t i = 0; i < s.count; i++) s.e[(s.head + i) % N].msg_id = 0;
        ESP_LOGI(TAG, "restored %u unsent results from RTC memory (next seq %u)",
                 (unsigned)s.count, (unsigned)s.next_seq);
    } else {
        memset(&s, 0, sizeof(s));
        s.magic = MAGIC;
        ESP_LOGI(TAG, "RTC queue empty or invalid, starting fresh");
    }
    seal();
}

uint32_t sf_push(uint32_t window_id, uint16_t boot, uint8_t cls, const float p[3])
{
    xSemaphoreTake(lock, portMAX_DELAY);
    if (s.count == N) {
        s.head = (s.head + 1) % N;
        s.count--;
        s.dropped++;
    }
    sf_entry_t *e = &s.e[(s.head + s.count) % N];
    e->seq = s.next_seq++;
    e->window_id = window_id;
    e->boot = boot;
    e->cls = cls;
    memcpy(e->p, p, sizeof(e->p));
    e->msg_id = 0;
    s.count++;
    if (s.count > max_depth) max_depth = s.count;
    uint32_t seq = e->seq;
    seal();
    xSemaphoreGive(lock);
    return seq;
}

bool sf_next_unsent(sf_entry_t *out)
{
    bool found = false;
    xSemaphoreTake(lock, portMAX_DELAY);
    for (uint32_t i = 0; i < s.count; i++) {
        sf_entry_t *e = &s.e[(s.head + i) % N];
        if (e->msg_id == 0) {
            *out = *e;
            found = true;
            break;
        }
    }
    xSemaphoreGive(lock);
    return found;
}

void sf_mark_sent(uint32_t seq, int32_t msg_id)
{
    xSemaphoreTake(lock, portMAX_DELAY);
    for (uint32_t i = 0; i < s.count; i++) {
        sf_entry_t *e = &s.e[(s.head + i) % N];
        if (e->seq == seq) {
            e->msg_id = msg_id;
            break;
        }
    }
    seal();
    xSemaphoreGive(lock);
}

void sf_ack(int32_t msg_id)
{
    xSemaphoreTake(lock, portMAX_DELAY);
    /* Remove the acknowledged entry; keep the order of the rest. */
    for (uint32_t i = 0; i < s.count; i++) {
        uint32_t idx = (s.head + i) % N;
        if (s.e[idx].msg_id == msg_id) {
            for (uint32_t j = i; j > 0; j--) s.e[(s.head + j) % N] = s.e[(s.head + j - 1) % N];
            s.head = (s.head + 1) % N;
            s.count--;
            break;
        }
    }
    seal();
    xSemaphoreGive(lock);
}

void sf_mark_all_unsent(void)
{
    xSemaphoreTake(lock, portMAX_DELAY);
    for (uint32_t i = 0; i < s.count; i++) s.e[(s.head + i) % N].msg_id = 0;
    seal();
    xSemaphoreGive(lock);
}

sf_stats_t sf_stats(void)
{
    xSemaphoreTake(lock, portMAX_DELAY);
    sf_stats_t st = {.restored = restored, .dropped = s.dropped, .depth = s.count, .max_depth = max_depth};
    xSemaphoreGive(lock);
    return st;
}
