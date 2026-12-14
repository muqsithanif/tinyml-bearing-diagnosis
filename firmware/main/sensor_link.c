#include "sensor_link.h"

#include <errno.h>
#include <string.h>

#include "esp_log.h"
#include "esp_task_wdt.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/task.h"
#include "lwip/sockets.h"
#include "model_config.h"
#include "sdkconfig.h"

static const char *TAG = "sensor";
static QueueHandle_t free_q, full_q;
static int capacity;

/* Receive exactly len bytes; keeps feeding the watchdog while the sensor is idle. */
static int recv_all(int sock, void *buf, size_t len)
{
    uint8_t *p = buf;
    while (len) {
        int r = recv(sock, p, len, 0);
        if (r > 0) {
            p += r;
            len -= r;
        } else if (r < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            esp_task_wdt_reset();
        } else {
            return -1;
        }
    }
    return 0;
}

static int connect_sensor(void)
{
    struct sockaddr_in a = {.sin_family = AF_INET, .sin_port = htons(CONFIG_BEARING_SENSOR_PORT)};
    inet_pton(AF_INET, CONFIG_BEARING_SENSOR_HOST, &a.sin_addr);
    int s = socket(AF_INET, SOCK_STREAM, IPPROTO_IP);
    if (s < 0) return -1;
    if (connect(s, (struct sockaddr *)&a, sizeof(a)) != 0) {
        close(s);
        return -1;
    }
    struct timeval tv = {.tv_sec = 1};
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    uint8_t hello[12] = {'H', 'E', 'L', 'O'};
    uint32_t fs = MODEL_FS, n = MODEL_WINDOW;
    memcpy(hello + 4, &fs, 4);
    memcpy(hello + 8, &n, 4);
    send(s, hello, sizeof(hello), 0);
    return s;
}

static void acq_task(void *arg)
{
    esp_task_wdt_add(NULL);
    for (;;) {
        int sock = connect_sensor();
        if (sock < 0) {
            esp_task_wdt_reset();
            vTaskDelay(pdMS_TO_TICKS(1000));
            continue;
        }
        ESP_LOGI(TAG, "connected to virtual sensor %s:%d", CONFIG_BEARING_SENSOR_HOST, CONFIG_BEARING_SENSOR_PORT);
        for (;;) {
            struct __attribute__((packed)) {
                char magic[4];
                uint32_t window_id, n;
                float shaft_hz;
                uint32_t flags;
            } h;
            if (recv_all(sock, &h, sizeof(h)) != 0) break;
            if (memcmp(h.magic, "BRG1", 4) != 0 || h.n == 0 || h.n > (uint32_t)capacity) {
                ESP_LOGE(TAG, "bad frame header (n=%u)", (unsigned)h.n);
                break;
            }
            frame_t *f;
            while (xQueueReceive(free_q, &f, pdMS_TO_TICKS(1000)) != pdTRUE) esp_task_wdt_reset();
            if (recv_all(sock, f->data, h.n * sizeof(float)) != 0) {
                xQueueSend(free_q, &f, 0);
                break;
            }
            f->window_id = h.window_id;
            f->n = h.n;
            f->shaft_hz = h.shaft_hz;
            f->flags = h.flags;
            xQueueSend(full_q, &f, portMAX_DELAY);
            send(sock, "A", 1, 0);
            esp_task_wdt_reset();
        }
        ESP_LOGW(TAG, "sensor connection closed");
        close(sock);
    }
}

void sensor_link_start(void *fq, void *uq, int cap)
{
    free_q = fq;
    full_q = uq;
    capacity = cap;
    xTaskCreatePinnedToCore(acq_task, "acq", 4096, NULL, 6, NULL, 0);
}
