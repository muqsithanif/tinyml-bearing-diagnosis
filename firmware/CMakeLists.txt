cmake_minimum_required(VERSION 3.16)
# Ethernet bring-up for the emulator (OpenCores MAC) comes from ESP-IDF's own example helper.
set(EXTRA_COMPONENT_DIRS components $ENV{IDF_PATH}/examples/common_components/protocol_examples_common)
include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(bearing_node)
