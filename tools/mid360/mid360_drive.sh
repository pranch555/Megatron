#!/bin/bash
# Record a hand drive on the Mid-360: driver, FAST-LIO and a bag, beside the
# running motor server, which this never touches.
#   mid360_drive.sh start    all three up; say when the AMR may move
#   mid360_drive.sh stop     bag first so it closes properly, then the rest
W=/mnt/ssd/tank_ros_ws; T=/mnt/ssd/tank_tmp; PIDS=$T/mid360_drive.pids
LOGS=/mnt/ssd/Megatron/logs; STAMP=$(date +%Y-%m-%d_%H-%M-%S)
# SIGINT must reach them: a background job otherwise starts with it ignored.
detach() { python3 -c "import os,signal,sys
signal.signal(signal.SIGINT, signal.SIG_DFL); os.setsid()
log=os.open(sys.argv[1], os.O_WRONLY|os.O_CREAT|os.O_TRUNC, 0o644); os.dup2(log,1); os.dup2(log,2)
os.execvp(sys.argv[2], sys.argv[2:])" "$@" & echo $!; }
if [ "${1:-}" = stop ]; then
    [ -f "$PIDS" ] || { echo "nothing recorded as running"; exit 0; }
    while read -r name pid; do
        kill -INT -- -"$pid" 2>/dev/null
        for i in $(seq 1 30); do kill -0 "$pid" 2>/dev/null || break; sleep 0.5; done
        if kill -0 "$pid" 2>/dev/null; then kill -TERM -- -"$pid" 2>/dev/null; echo "$name needed TERM"; else echo "$name stopped"; fi
    done < "$PIDS"
    rm -f "$PIDS"; exit 0
fi
[ -f "$PIDS" ] && { echo "already running; stop it first"; exit 1; }
[ "$(cat /sys/class/net/enP8p1s0/carrier 2>/dev/null)" = 1 ] || { echo "NO LiDAR LINK: is it powered?"; exit 1; }
ping -c 2 -W 1 192.168.1.167 >/dev/null || { echo "link is up but the sensor does not answer yet"; exit 1; }
set +u; source $W/tank_env.sh; set +u
: > "$PIDS"; stop_all() { echo "FAILED: $1"; tail -15 "$2" | cut -c1-120; "$0" stop; exit 1; }
DL=$LOGS/livox_s_$STAMP.log; FL=$LOGS/fastlio_mid360_$STAMP.log; BL=$LOGS/bag_mid360_$STAMP.log; BAG=/mnt/ssd/bags/mid360_$STAMP
p=$(detach "$DL" ros2 launch livox_ros_driver2 msg_MID360s_launch.py); echo "driver $p" >> "$PIDS"
t0=$SECONDS; until timeout 4 ros2 topic echo /livox/imu --once >/dev/null 2>&1; do [ $((SECONDS-t0)) -ge 40 ] && stop_all "no /livox/imu" "$DL"; done
echo "driver up after $((SECONDS-t0)) s"
p=$(detach "$FL" ros2 launch fast_lio mapping.launch.py config_file:=mid360.yaml rviz:=false); sed -i "1i fastlio $p" "$PIDS"
t0=$SECONDS; until grep -q "IMU Initial Done" "$FL" 2>/dev/null; do [ $((SECONDS-t0)) -ge 60 ] && stop_all "FAST-LIO never reached IMU Initial Done" "$FL"; sleep 1; done
t0=$SECONDS; until timeout 4 ros2 topic echo /Odometry --once >/dev/null 2>&1; do [ $((SECONDS-t0)) -ge 45 ] && stop_all "no /Odometry" "$FL"; done
echo "FAST-LIO up, /Odometry live"
p=$(detach "$BL" timeout -s INT 3600 ros2 bag record -o "$BAG" /livox/lidar /livox/imu /Odometry); sed -i "1i bag $p" "$PIDS"
sleep 3; ls "$BAG" >/dev/null 2>&1 && echo "recording to $BAG (stops by itself after 60 min)" || stop_all "bag did not start" "$BL"
