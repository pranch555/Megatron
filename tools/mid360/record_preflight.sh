#!/bin/bash
# Run when Pranav says ready, BEFORE starting anything. Read only. Exit 0 means go.
T=/mnt/ssd/tank_tmp; bad=0
ok() { echo "  ok    $1"; }; no() { echo "  STOP  $1"; bad=1; }
[ "$(cat /sys/class/net/enP8p1s0/carrier 2>/dev/null)" = 1 ] && ok "LiDAR cable link up" || no "LiDAR link down: check power and Ethernet"
ping -c 2 -W 1 192.168.1.167 >/dev/null 2>&1 && ok "LiDAR answers at 192.168.1.167" || no "LiDAR not answering"
/mnt/ssd/tank_venv/bin/python - <<'PY' || bad=1
import sys
from smbus2 import SMBus
try:
    with SMBus(7) as b:
        d = b.read_i2c_block_data(0x34, 0x00, 2)
except Exception as e:
    print("  STOP  motor board not answering:", e); sys.exit(1)
v = (d[0] | d[1] << 8)/1000
print(("  ok   " if v >= 11.8 else "  STOP ") + " battery %.2f V (3S; want at least 11.8 V, full is 12.6)" % v)
sys.exit(0 if v >= 11.8 else 1)
PY
n=$(ps -eo cmd | grep -cE "[l]ivox_ros_driver2_node|[f]astlio_mapping|[b]ag record|[b]ag play|[c]ontrol_node_v3")
[ "$n" = 0 ] && ok "nothing left running" || no "$n leftover processes"
[ -f $T/mid360_drive.pids ] && no "old recording marker $T/mid360_drive.pids" || ok "no old recording marker"
c=/mnt/ssd/tank_ros_ws/install/fast_lio/share/fast_lio/config/mid360.yaml
grep -q "point_filter_num: 1" $c && grep -q "dense_publish_en: true" $c && ok "FAST-LIO set to all points, dense" || no "FAST-LIO config is not all points"
f=$(df --output=avail -BG /mnt/ssd | tail -1 | tr -dc 0-9); [ "$f" -gt 20 ] && ok "disk free ${f} GB" || no "disk low"
[ $bad = 0 ] && echo "PREFLIGHT PASS" || echo "PREFLIGHT FAILED"; exit $bad
