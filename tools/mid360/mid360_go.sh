#!/bin/bash
# Bring the Mid-360 chain up CLEAN, then record. The pose delay flips per driver
# start (MID360_PLAN section 5), so this checks the age and restarts until clean.
# It never opens the .db3: reading a live one killed the recorder on 2026-11-03.
W=/mnt/ssd/tank_ros_ws; T=/mnt/ssd/tank_tmp; PIDS=$T/mid360_drive.pids; LOGS=/mnt/ssd/Megatron/logs; LIMIT=100
[ "$(cat /sys/class/net/enP8p1s0/carrier 2>/dev/null)" = 1 ] || { echo "NO LIDAR LINK"; exit 1; }
ping -c 2 -W 1 192.168.1.167 >/dev/null || { echo "LINK UP BUT SENSOR NOT ANSWERING"; exit 1; }
[ -f "$PIDS" ] && { echo "a run is already recorded as going; stop it first"; exit 1; }
set +u; source $W/tank_env.sh >/dev/null 2>&1
detach() { python3 -c "import os,signal,sys
signal.signal(signal.SIGINT, signal.SIG_DFL); os.setsid()
log=os.open(sys.argv[1], os.O_WRONLY|os.O_CREAT|os.O_TRUNC, 0o644); os.dup2(log,1); os.dup2(log,2)
os.execvp(sys.argv[2], sys.argv[2:])" "$@" & echo $!; }
age() { python3 $T/odom_probe.py "$1" 2>&1 | sed -nE "s/.*ms p1 [0-9]+ p50 ([0-9]+) p99.*/\1/p"; }
drops() { awk "NR>1{s+=\$NF} END{print s+0}" /proc/net/udp; }
$T/lw_clean.sh >/dev/null 2>&1
for try in 1 2 3 4 5 6 7 8; do
  STAMP=$(date +%Y-%m-%d_%H-%M-%S); FL=$LOGS/fastlio_mid360_$STAMP.log; BL=$LOGS/bag_mid360_$STAMP.log; BAG=/mnt/ssd/bags/mid360_$STAMP
  D=$(detach $LOGS/livox_s_$STAMP.log ros2 launch livox_ros_driver2 msg_MID360s_launch.py)
  n=0; until timeout 4 ros2 topic echo /livox/imu --once >/dev/null 2>&1 || [ $n -ge 8 ]; do n=$((n+1)); done
  F=$(detach $FL ros2 launch fast_lio mapping.launch.py config_file:=mid360.yaml rviz:=false)
  n=0; until grep -q "IMU Initial Done" $FL 2>/dev/null || [ $n -ge 40 ]; do sleep 0.5; n=$((n+1)); done; sleep 2
  d0=$(drops); a=$(age 6); Q=$(pgrep -x fastlio_mapping | head -1)
  echo "try $try: age ${a:-none} ms | udp drops +$(( $(drops) - d0 )) | fastlio cpu $(top -b -n1 -p ${Q:-1} | tail -1 | awk "{print \$9}")% shm maps $(grep -c fastrtps /proc/${Q:-1}/maps 2>/dev/null)"
  if [ -n "$a" ] && [ "$a" -lt $LIMIT ]; then
    B=$(detach $BL timeout -s INT 3600 ros2 bag record -o $BAG /livox/lidar /livox/imu /Odometry); sleep 4
    a2=$(age 6); s1=$(stat -c %s $BAG/*.db3 2>/dev/null || echo 0); k=0
    while [ $k -lt 20 ]; do sleep 1; s2=$(stat -c %s $BAG/*.db3 2>/dev/null || echo 0); [ "$s2" -gt "$s1" ] && break; k=$((k+1)); done
    echo "   with the recorder: age ${a2:-none} ms | file ${s1} -> ${s2} bytes | recorder $(kill -0 $B 2>/dev/null && echo alive || echo DEAD)"
    if [ -n "$a2" ] && [ "$a2" -lt $LIMIT ] && [ "$s2" -gt "$s1" ] && kill -0 $B 2>/dev/null; then
      printf "bag %s\nfastlio %s\ndriver %s\n" $B $F $D > $PIDS
      echo "READY try $try, recording to $BAG, started $(date +%H:%M:%S), stops itself after 60 min"; exit 0
    fi
    rm -rf "$BAG"
  fi
  $T/lw_clean.sh >/dev/null 2>&1; sleep 1
done
echo "FAILED: no clean start in 8 tries"; exit 1
