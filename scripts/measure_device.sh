#!/bin/bash
# On-device resources of each model variant, measured in QEMU with -icount
# (virtual time advances one step per executed instruction, so cycle-counter deltas
# become instruction counts). Writes results/firmware/device_<variant>.log
#
#   bash scripts/measure_device.sh extended_feature_mlp_fs16000:8192 extended_raw_cnn_fs4000:98304
set -u
R=$(cd "$(dirname "$0")/.." && pwd)
PY=${PY:-python}
. "$HOME/esp/esp-idf/export.sh" > /dev/null 2>&1
mkdir -p "$R/results/firmware"
for spec in "$@"; do
  run=${spec%%:*}; arena=${spec##*:}
  echo "=== $run (arena $arena)"
  TF_CPP_MIN_LOG_LEVEL=3 $PY "$R/scripts/export_firmware_model.py" "artifacts/$run" --arena "$arena" | tail -1
  (cd "$R/firmware" && idf.py -B "$HOME/build/bearing_node" build > /tmp/measure_build.log 2>&1) || { tail -20 /tmp/measure_build.log; continue; }
  (cd "$R/firmware" && idf.py -B "$HOME/build/bearing_node" size > "$R/results/firmware/size_$run.txt" 2>&1)
  mosquitto -p 1883 > /dev/null 2>&1 & MQ=$!
  TF_CPP_MIN_LOG_LEVEL=3 $PY "$R/scripts/virtual_sensor.py" --bearings K001,KA04,KI18 --recordings 1 \
      --manifest /tmp/measure_manifest.csv > /tmp/measure_vs.log 2>&1 & VS=$!
  sleep 2
  (cd "$R/firmware" && timeout 150 idf.py -B "$HOME/build/bearing_node" qemu --qemu-extra-args "-icount shift=0" \
      > /tmp/measure_qemu.log 2>&1)
  kill $MQ $VS 2> /dev/null; wait $MQ $VS 2> /dev/null
  grep -a "classifier:\|buffers allocated\|node: status" /tmp/measure_qemu.log | tail -3 | tee "$R/results/firmware/device_$run.log"
done
