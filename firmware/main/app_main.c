/*
 * Bearing condition node: acquisition -> high-pass -> features / raw window ->
 * int8 classifier -> store-and-forward queue -> MQTT (QoS 1). Task watchdog on the
 * acquisition and processing tasks.
 */
#include <stdio.h>
#include <string.h>

#include "bearing_dsp.h"
#include "classifier.h"
#include "esp_event.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_netif.h"
#include "esp_system.h"
#include "esp_cpu.h"
#include "esp_private/system_internal.h"
#include "esp_task_wdt.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/task.h"
#include "model_config.h"
#include "mqtt_link.h"
#include "nvs.h"
#include "nvs_flash.h"
#include "protocol_examples_common.h"
#include "sensor_link.h"
#include "sf_queue.h"

#define N_FRAMES 2

static const char *TAG = "node";
static bd_ctx_t dsp;
static QueueHandle_t free_q, full_q;
static float *hp;
static uint16_t boot_count;
static uint32_t windows_done;

/* Cycle-counter readings, averaged over processed windows. Only meaningful when QEMU runs
 * with -icount (virtual time advances per executed instruction); ccount_cal is the counter
 * delta of a loop of exactly 2001 instructions, used to convert counts to instructions. */
static uint32_t ccount_cal;
static uint64_t ccount_dsp_sum, ccount_inf_sum;

static uint32_t calibrate_ccount(void)
{
    uint32_t t0 = esp_cpu_get_cycle_count();
    __asm__ __volatile__("movi a8, 1000\n1: addi a8, a8, -1\n bnez a8, 1b\n" ::: "a8");
    return esp_cpu_get_cycle_count() - t0;
}

/*
 * Task watchdog expiry: do a full digital system reset (as ESP-IDF does on the ESP32 after
 * a cache error) instead of the default CPU reset. A system reset also returns the digital
 * peripherals (timers, watchdogs, Ethernet MAC) to their reset state.
 * Observed in QEMU (esp_develop_9.2.2): after the default CPU reset the restarted firmware
 * faulted in esp_timer_init (interrupt allocation) on every boot; with a system reset it
 * boots normally. Behaviour on a physical board has not been checked.
 * The hint keeps the reset reason reported as task_wdt after the restart.
 */
void esp_task_wdt_isr_user_handler(void)
{
    esp_reset_reason_set_hint(ESP_RST_TASK_WDT);
    esp_restart_noos_dig();
}

static const char *reset_reason_str(esp_reset_reason_t r)
{
    switch (r) {
    case ESP_RST_POWERON: return "power_on";
    case ESP_RST_SW: return "software";
    case ESP_RST_PANIC: return "panic";
    case ESP_RST_INT_WDT: return "interrupt_wdt";
    case ESP_RST_TASK_WDT: return "task_wdt";
    case ESP_RST_WDT: return "other_wdt";
    default: return "other";
    }
}

static uint16_t bump_boot_counter(void)
{
    nvs_handle_t h;
    uint16_t n = 0;
    ESP_ERROR_CHECK(nvs_open("node", NVS_READWRITE, &h));
    nvs_get_u16(h, "boot", &n);
    n++;
    nvs_set_u16(h, "boot", n);
    nvs_commit(h);
    nvs_close(h);
    return n;
}

static void proc_task(void *arg)
{
    esp_task_wdt_add(NULL);
    float feat[BD_N_FEATURES];
    float p[3];
    for (;;) {
        frame_t *f;
        if (xQueueReceive(full_q, &f, pdMS_TO_TICKS(1000)) != pdTRUE) {
            esp_task_wdt_reset();
            continue;
        }
        if (mqtt_link_hang_requested()) {
            ESP_LOGW(TAG, "stalling processing task (fault injection)");
            for (;;) {
            }
        }
        if (f->flags & FRAME_WARMUP) {
            bd_hp_reset(&dsp);
            bd_hp_process(&dsp, f->data, hp, f->n);
        } else if (f->n == MODEL_WINDOW) {
            uint32_t t0 = esp_cpu_get_cycle_count();
            bd_hp_process(&dsp, f->data, hp, f->n);
            esp_err_t err = bd_features(&dsp, f->data, hp, f->shaft_hz, feat);
            uint32_t t1 = esp_cpu_get_cycle_count();
            if (err == ESP_OK) err = classifier_run(feat, f->data, f->n, p);
            uint32_t t2 = esp_cpu_get_cycle_count();
            if (err == ESP_OK) {
                ccount_dsp_sum += t1 - t0;
                ccount_inf_sum += t2 - t1;
                int cls = 0;
                for (int k = 1; k < 3; k++) if (p[k] > p[cls]) cls = k;
                sf_push(f->window_id, boot_count, cls, p);
                mqtt_link_kick();
                windows_done++;
            } else {
                ESP_LOGE(TAG, "window %u: %s", (unsigned)f->window_id, esp_err_to_name(err));
            }
        }
        xQueueSend(free_q, &f, portMAX_DELAY);
        esp_task_wdt_reset();
    }
}

static void status_cb(void *arg)
{
    sf_stats_t q = sf_stats();
    char buf[384];
    uint32_t w = windows_done ? windows_done : 1;
    snprintf(buf, sizeof(buf),
             "{\"boot\":%u,\"reset\":\"%s\",\"uptime_s\":%lld,\"heap_free\":%u,\"heap_min\":%u,"
             "\"arena_used\":%u,\"windows\":%u,\"queue\":%u,\"queue_max\":%u,\"dropped\":%u,\"restored\":%u,"
             "\"ccount_cal\":%u,\"ccount_dsp\":%u,\"ccount_inf\":%u}",
             boot_count, reset_reason_str(esp_reset_reason()), esp_timer_get_time() / 1000000,
             (unsigned)esp_get_free_heap_size(), (unsigned)esp_get_minimum_free_heap_size(),
             (unsigned)classifier_arena_used(), (unsigned)windows_done, (unsigned)q.depth, (unsigned)q.max_depth, (unsigned)q.dropped,
             (unsigned)q.restored, (unsigned)ccount_cal, (unsigned)(ccount_dsp_sum / w),
             (unsigned)(ccount_inf_sum / w));
    mqtt_link_publish_status(buf);
    ESP_LOGI(TAG, "status %s", buf);
}

void app_main(void)
{
    esp_err_t err = nvs_flash_init();
    if (err == ESP_ERR_NVS_NO_FREE_PAGES || err == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        err = nvs_flash_init();
    }
    ESP_ERROR_CHECK(err);
    boot_count = bump_boot_counter();
    ESP_LOGI(TAG, "boot %u, reset reason %s, model %s, fs %d Hz, window %d", boot_count,
             reset_reason_str(esp_reset_reason()), MODEL_NAME, MODEL_FS, MODEL_WINDOW);
    sf_init();
    ccount_cal = calibrate_ccount();

    bd_config_t cfg = {.fs = MODEL_FS, .n = MODEL_WINDOW, .sos = MODEL_SOS, .bpfo_order = MODEL_BPFO_ORDER,
                       .bpfi_order = MODEL_BPFI_ORDER, .env_max_hz = MODEL_ENV_MAX_HZ, .search_hz = MODEL_SEARCH_HZ};
    ESP_ERROR_CHECK(bd_init(&dsp, &cfg));
    ESP_ERROR_CHECK(classifier_init());

    hp = heap_caps_malloc(MODEL_WINDOW * sizeof(float), MALLOC_CAP_8BIT);
    free_q = xQueueCreate(N_FRAMES, sizeof(frame_t *));
    full_q = xQueueCreate(N_FRAMES, sizeof(frame_t *));
    assert(hp && free_q && full_q);
    for (int i = 0; i < N_FRAMES; i++) {
        frame_t *f = calloc(1, sizeof(frame_t));
        f->data = heap_caps_malloc(MODEL_WINDOW * sizeof(float), MALLOC_CAP_8BIT);
        assert(f && f->data);
        xQueueSend(free_q, &f, 0);
    }
    ESP_LOGI(TAG, "buffers allocated, free heap %u, largest block %u", (unsigned)esp_get_free_heap_size(),
             (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_8BIT));

    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    ESP_ERROR_CHECK(example_connect());
    ESP_LOGI(TAG, "network up");

    mqtt_link_start(boot_count);
    xTaskCreatePinnedToCore(proc_task, "proc", 8192, NULL, 5, NULL, 1);
    sensor_link_start(free_q, full_q, MODEL_WINDOW);

    const esp_timer_create_args_t t = {.callback = status_cb, .name = "status"};
    esp_timer_handle_t timer;
    ESP_ERROR_CHECK(esp_timer_create(&t, &timer));
    ESP_ERROR_CHECK(esp_timer_start_periodic(timer, 5 * 1000000));
}
