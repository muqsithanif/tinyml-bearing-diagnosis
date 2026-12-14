idf_component_register(SRCS "app_main.c" "sensor_link.c" "sf_queue.c" "mqtt_link.c" "classifier.cc" "model_data.cc"
                       INCLUDE_DIRS "."
                       PRIV_REQUIRES bearing_dsp protocol_examples_common esp_netif nvs_flash mqtt esp_timer lwip
                                     esp_system esp_rom)
