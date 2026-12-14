#!/bin/bash
# Parallel, resumable download of the Paderborn archives (4 connections).
D=$HOME/data/paderborn/raw; mkdir -p "$D"; cd "$D"
BASE=https://groups.uni-paderborn.de/kat/BearingDataCenter
one() { for t in 1 2 3 4 5; do wget -q -c "$BASE/$1.rar" && { echo "$(date +%T) $1 $(stat -c %s $1.rar)"; return; }; sleep 10; done; echo "FAILED $1"; }
export -f one; export BASE
printf '%s\n' K005 K006 KA01 KA03 KA04 KA05 KA06 KA07 KA08 KA09 KA15 KA16 KA22 KA30 KB23 KB24 KB27 KI01 KI03 KI04 KI05 KI07 KI08 KI14 KI16 KI17 KI18 KI21 | xargs -P 4 -I{} bash -c 'one {}'
echo DONE
