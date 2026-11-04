#!/bin/bash
# Point the Mid-360S config at this sensor, start the driver, and measure its topics.
W=/mnt/ssd/tank_ros_ws
for c in $W/src/livox_ros_driver2/config/MID360s_config.json $W/install/livox_ros_driver2/share/livox_ros_driver2/config/MID360s_config.json; do
    r=$(readlink -f "$c")
    [ -f "$r.bak-stock-2026-11-02" ] || cp "$r" "$r.bak-stock-2026-11-02"
    sed -i -E "s/\"host_ip\"( *): \"[0-9.]+\"/\"host_ip\"\1: \"192.168.1.50\"/; s/\"ip\"( *): \"[0-9.]+\"/\"ip\"\1: \"192.168.1.167\"/" "$r"
    echo "$r: $(grep -E "host_ip|\"ip\"" "$r" | tr -s " " | tr "\n" " ")"
done
set +u; source $W/tank_env.sh; set -u 2>/dev/null; set +u
L=/mnt/ssd/Megatron/logs/livox_s_$(date +%Y-%m-%d_%H-%M-%S).log
setsid ros2 launch livox_ros_driver2 msg_MID360s_launch.py > "$L" 2>&1 &
P=$!
echo "driver pgid $P log $L"
sleep 8
echo "--- topics"; ros2 topic list 2>/dev/null | grep -E "livox" ; 
for t in /livox/lidar /livox/imu; do echo "--- $t"; ros2 topic info $t 2>/dev/null | grep -E "Type|Publisher count"; timeout -s INT 7 ros2 topic hz $t 2>/dev/null | grep "average rate" | tail -1; done
echo "--- one IMU message"; timeout 5 ros2 topic echo /livox/imu --once 2>/dev/null | grep -E "sec:|nanosec:|frame_id|^  x:|^  y:|^  z:" | head -10 | tr -s " " | tr "\n" " "; echo
echo "--- one cloud header"; timeout 5 ros2 topic echo /livox/lidar --once --no-arr 2>/dev/null | grep -E "sec:|nanosec:|frame_id|point_num|timebase|lidar_id" | tr -s " " | tr "\n" " "; echo; date +"jetson clock %s"
echo "--- driver log"; sed "s/\x1b\[[0-9;]*m//g" "$L" | cut -c1-120 | tail -14
kill -TERM -$P 2>/dev/null; sleep 2; kill -KILL -$P 2>/dev/null
echo "driver stopped"
