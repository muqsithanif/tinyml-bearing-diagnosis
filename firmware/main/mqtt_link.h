#pragma once
#include <stdbool.h>
#include <stdint.h>

void mqtt_link_start(uint16_t boot);
void mqtt_link_kick(void);       /* new result queued */
bool mqtt_link_hang_requested(void);
void mqtt_link_publish_status(const char *json);
