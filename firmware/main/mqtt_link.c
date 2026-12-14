/*
 * Publishes queued results with QoS 1 (at least once). A result leaves the queue only
 * when its PUBACK arrives; after a disconnect every unacknowledged result is sent again,
 * so the subscriber may see duplicates (same boot+seq) but should never miss a result.
 */
#include "mqtt_link.h"

#include <stdio.h>
#include <string.h>

#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "mqtt_client.h"
#include "sdkconfig.h"
#include "sf_queue.h"

#define MAX_IN_FLIGHT 8

static const char *TAG = "mqtt";
static const char *CLASS_NAMES[3] = {"healthy", "outer_race", "inner_race"};
static esp_mqtt_client_handle_t client;
static TaskHandle_t pub_task_handle;
static volatile bool connected;
static volatile bool hang_requested;
static volatile int in_flight;
static char topic_diag[64], topic_status[64], topic_cmd[64];

static void on_event(void *arg, esp_event_base_t base, int32_t id, void *data)
{
    esp_mqtt_event_handle_t ev = data;
    switch ((esp_mqtt_event_id_t)id) {
    case MQTT_EVENT_CONNECTED:
        ESP_LOGI(TAG, "connected to broker");
        connected = true;
        in_flight = 0;
        sf_mark_all_unsent();
        esp_mqtt_client_subscribe(client, topic_cmd, 1);
        esp_mqtt_client_publish(client, topic_status, "{\"online\":true}", 0, 1, 1);
        mqtt_link_kick();
        break;
    case MQTT_EVENT_DISCONNECTED:
        if (connected) ESP_LOGW(TAG, "broker connection lost, results are kept in the queue");
        connected = false;
        sf_mark_all_unsent();
        in_flight = 0;
        break;
    case MQTT_EVENT_PUBLISHED:
        sf_ack(ev->msg_id);
        if (in_flight > 0) in_flight--;
        mqtt_link_kick();
        break;
    case MQTT_EVENT_DATA:
        if (ev->topic_len == (int)strlen(topic_cmd) && memcmp(ev->topic, topic_cmd, ev->topic_len) == 0 &&
            ev->data_len == 4 && memcmp(ev->data, "hang", 4) == 0) {
#if CONFIG_BEARING_FAULT_INJECTION
            ESP_LOGW(TAG, "fault injection: processing task will stop feeding the watchdog");
            hang_requested = true;
#endif
        }
        break;
    default:
        break;
    }
}

static void pub_task(void *arg)
{
    char buf[160];
    for (;;) {
        ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(1000));
        sf_entry_t e;
        while (connected && in_flight < MAX_IN_FLIGHT && sf_next_unsent(&e)) {
            int len = snprintf(buf, sizeof(buf),
                               "{\"boot\":%u,\"seq\":%u,\"win\":%u,\"cls\":\"%s\",\"p\":[%.4f,%.4f,%.4f],\"p_fault\":%.4f}",
                               e.boot, (unsigned)e.seq, (unsigned)e.window_id, CLASS_NAMES[e.cls], e.p[0], e.p[1],
                               e.p[2], 1.0f - e.p[0]);
            int id = esp_mqtt_client_publish(client, topic_diag, buf, len, 1, 0);
            if (id <= 0) break;
            sf_mark_sent(e.seq, id);
            in_flight++;
        }
    }
}

void mqtt_link_kick(void)
{
    if (pub_task_handle) xTaskNotifyGive(pub_task_handle);
}

bool mqtt_link_hang_requested(void) { return hang_requested; }

void mqtt_link_publish_status(const char *json)
{
    if (connected) esp_mqtt_client_publish(client, topic_status, json, 0, 0, 1);
}

void mqtt_link_start(uint16_t boot)
{
    snprintf(topic_diag, sizeof(topic_diag), "bearing/%s/diagnosis", CONFIG_BEARING_NODE_ID);
    snprintf(topic_status, sizeof(topic_status), "bearing/%s/status", CONFIG_BEARING_NODE_ID);
    snprintf(topic_cmd, sizeof(topic_cmd), "bearing/%s/cmd", CONFIG_BEARING_NODE_ID);
    const esp_mqtt_client_config_t cfg = {
        .broker.address.uri = CONFIG_BEARING_BROKER_URI,
        .credentials.client_id = CONFIG_BEARING_NODE_ID,
        .session.keepalive = 5,
        .session.last_will = {.topic = topic_status, .msg = "{\"online\":false}", .qos = 1, .retain = 1},
        .network.reconnect_timeout_ms = 2000,
        .network.timeout_ms = 3000,
    };
    client = esp_mqtt_client_init(&cfg);
    esp_mqtt_client_register_event(client, ESP_EVENT_ANY_ID, on_event, NULL);
    xTaskCreatePinnedToCore(pub_task, "pub", 4096, NULL, 5, &pub_task_handle, 0);
    esp_mqtt_client_start(client);
}
