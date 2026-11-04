#!/bin/bash
# After Pranav says ready: preflight, motor server, 30 s parked capture, recording.
# Stops at the first failure. No wheel moves: the motors only answer the console.
T=/mnt/ssd/tank_tmp; M=/mnt/ssd/Megatron
echo "== 1. preflight"; bash $T/record_preflight.sh || { echo "STOPPED AT PREFLIGHT"; exit 1; }
echo "== 2. motor server"
nohup python3 $T/amr_start.py --drive > $T/rs_amr_start.log 2>&1 < /dev/null &
n=0; until curl -s -m 1 http://127.0.0.1:8080/api/state > $T/rs_state.json 2>/dev/null && [ -s $T/rs_state.json ]; do n=$((n+1)); [ $n -ge 45 ] && { echo "CONSOLE NOT UP"; sed "s/\x1b\[[0-9;]*m//g" $T/amr_run.log | tail -12 | cut -c1-120; exit 1; }; sleep 1; done
python3 -c "import json; s=json.load(open('$T/rs_state.json')); print('   console up after $n s: mode', s.get('mode'), 'phase', s.get('phase'), 'lidar', s.get('lidar'), 'safety', (s.get('safety') or {}).get('state'), 'battery', s.get('battery_v') or s.get('batt_v'))"
sed "s/\x1b\[[0-9;]*m//g" $T/amr_run.log | grep -E "motor board|motors  |CHECKPOINT|LOOP |armed|ARMED|disabled" | head -5 | cut -c1-110
echo "== 3. parked capture, 30 s"; cd $M; /mnt/ssd/tank_venv/bin/python mid360_capture.py record --seconds 30 --tag enclosure --note "parked, wood floor, enclosure on, all wires tucked" 2>&1 | tail -3 | cut -c1-120
ls -t /mnt/ssd/mid360_captures/*enclosure*.npz | head -1 | xargs ls -la | awk '{print "   ", $5, $NF}'
echo "== 4. recording"; rm -f $T/mid360_drive.pids; bash $T/mid360_go.sh 2>&1 | cut -c1-130
[ -f $T/mid360_drive.pids ] || { echo "RECORDING DID NOT START"; exit 1; }
B=$(ls -dt /mnt/ssd/bags/mid360_* | head -1); s1=$(stat -c %s $B/*.db3); sleep 4; s2=$(stat -c %s $B/*.db3)
echo "== 5. confirm by file size only: $s1 -> $s2 bytes in 4 s"; [ "$s2" -gt "$s1" ] && echo "RECORDING_CONFIRMED $B $(date +%H:%M:%S)" || echo "RECORDING NOT GROWING"
