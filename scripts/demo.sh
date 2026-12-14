#!/bin/bash
# Live demo in one tmux window: ESP32 firmware in QEMU, virtual sensor, MQTT monitor.
# Needs the node firmware built (BUILD, default firmware/build), tmux and mosquitto.
# Keys in the monitor pane: c cut the link, r restore it, h hang the node, q quit.
set -eu
R=$(cd "$(dirname "$0")/.." && pwd)
PY=${BEARING_PY:-$HOME/venvs/tinyml/bin/python}
BUILD=${BUILD:-$R/firmware/build}
BEARINGS=${BEARINGS:-K001,KA04,KI18,KA22}
IDF=${IDF_PATH:-$HOME/esp/esp-idf}
# idf.py turns the emulated watchdogs off by default; the demo needs them.
WDT='-global driver=timer.esp32.timg,property=wdt_disable,value=false'
W=$(mktemp -d)
S=bearing-demo
tmux kill-session -t $S 2> /dev/null || true
mosquitto -p 1884 > "$W/mosquitto.log" 2>&1 & MQ=$!
trap 'tmux kill-session -t $S 2> /dev/null || true; kill $MQ; wait $MQ 2> /dev/null || true; rm -rf "$W"' EXIT
tmux new-session -d -s $S -x "${COLS:-150}" -y "${ROWS:-40}" \
  "$PY $R/scripts/demo_monitor.py $W/manifest.csv; tmux kill-session -t $S"
tmux set -t $S status off
tmux set -t $S pane-border-status top
tmux set -t $S pane-border-format ' #{pane_title} '
tmux select-pane -t $S:0.0 -T "Results over MQTT (PC)"
tmux split-window -t $S:0.0 -h -b -l 55% \
  ". $IDF/export.sh > /dev/null 2>&1; cd $R/firmware; idf.py -B $BUILD qemu --qemu-extra-args '$WDT' 2>&1 | grep -a --line-buffered ' node: \| mqtt: \| sfq: \|task_wdt\|^rst:\|sensor:' | grep -a --line-buffered -v 'status {' | cut -c1-110"
tmux select-pane -t $S:0.0 -T "ESP32 firmware (QEMU)"
tmux split-window -t $S:0.0 -v -l 5 \
  "$PY $R/scripts/virtual_sensor.py --bearings $BEARINGS --recordings 2 --realtime --loop --manifest $W/manifest.csv"
tmux select-pane -t $S:0.1 -T "Virtual sensor: Paderborn recordings (PC)"
tmux select-pane -t $S:0.2
if [ -t 1 ]; then tmux attach -t $S; else while tmux has-session -t $S 2> /dev/null; do sleep 1; done; fi
