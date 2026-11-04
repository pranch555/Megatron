#!/bin/bash
# After Pranav says done: close the bag first, extract while the motor server is alive
# (extract_drive3 reads its clock from /api/state), then stop the motors cleanly.
T=/mnt/ssd/tank_tmp; M=/mnt/ssd/Megatron
B=$(ls -dt /mnt/ssd/bags/mid360_* | head -1); LOG=$(ls -t $M/logs/drive_v3_*.jsonl | head -1)
echo "bag $B"; echo "log $LOG"
echo "== 1. stop recording"; bash $T/mid360_drive.sh stop 2>&1 | cut -c1-100; sleep 1
ls -la $B | awk '{print "   ", $5, $NF}' | tail -2; grep -E "message_count|nanoseconds:" $B/metadata.yaml | head -3
echo "== 2. extract"; set +u; source /mnt/ssd/tank_ros_ws/tank_env.sh >/dev/null 2>&1; set -u
OUT=$T/drive5.npz; python3 $T/extract_drive3.py $B/$(basename $B)_0.db3 $LOG $OUT 2>&1 | tail -4 | cut -c1-170
ls -la $OUT | awk '{print "   ", $5, $NF}'
echo "== 3. stop motors"; curl -s -m 2 http://127.0.0.1:8080/api/state | python3 -c "import json,sys; s=json.load(sys.stdin); print('   before stop: mode',s.get('mode'),'battery',s.get('battery_v'), s.get('batt_v'))"; bash $T/amr_stop.sh 2>&1 | tail -5 | cut -c1-100
sleep 1; echo "== 4. left running: $(ps -eo cmd | grep -cE '[c]ontrol_node_v3|[l]ivox_ros_driver2_node|[f]astlio_mapping|[b]ag record')"; bash $T/lw_clean.sh 2>&1 | tail -2 | cut -c1-80
/mnt/ssd/tank_venv/bin/python - <<'PY'
from smbus2 import SMBus
try:
    with SMBus(7) as b:
        d = b.read_i2c_block_data(0x34, 0x00, 2)
    print("   battery after stop %.2f V" % ((d[0] | d[1] << 8)/1000))
except Exception as e:
    print("   board:", e)
PY
