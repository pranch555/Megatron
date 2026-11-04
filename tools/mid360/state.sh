#!/bin/bash
echo "== date"; date
echo "== jetson git"; cd /mnt/ssd/Megatron && git log --oneline -1
echo "== ports"; ss -ltnp 2>/dev/null | awk 'NR==1 || /:8080|:8090/'
echo "== processes, newest last"; ps -eo pid,ppid,etime,cmd --sort=start_time | cut -c1-150 | awk '/python|ros2|fastlio|livox|run_tank|timeout/ && !/awk/' 
echo "== state"; curl -s -m 3 http://localhost:8080/api/state | /mnt/ssd/tank_venv/bin/python -c "
import json,sys
s=json.load(sys.stdin)
print({k:s.get(k) for k in ('mode','phase','lidar','battery_v','batt_v')})
print('safety',s.get('safety'))
print('pose',s.get('pose'))"
echo "== links"; curl -s -m 3 http://localhost:8090/api/links | cut -c1-300; echo
echo "== tank_tmp"; ls -la --time-style=+%m-%d_%H:%M /mnt/ssd/tank_tmp | cut -c24-
echo "== bags"; du -sh /mnt/ssd/bags/* 2>/dev/null
echo "== captures"; ls /mnt/ssd/mid360_captures | tail -30; du -sh /mnt/ssd/mid360_captures
echo "== newest logs"; ls -lat --time-style=+%m-%d_%H:%M /mnt/ssd/Megatron/logs | head -8 | cut -c24-
echo "== ros config"; ls -la --time-style=+%m-%d_%H:%M /mnt/ssd/tank_ros_ws/src/livox_ros_driver2/config/MID360s_config.json* /mnt/ssd/tank_ros_ws/src/FAST_LIO_ROS2/config/mid360.yaml* /mnt/ssd/tank_ros_ws/install/fast_lio/share/fast_lio/config/mid360.yaml* 2>&1 | cut -c24-
find /mnt/ssd/tank_ros_ws/install -name 'MID360s_config.json*' 2>/dev/null
find /mnt/ssd/tank_ros_ws/src -maxdepth 3 -name 'msg_MID360s_launch.py' 2>/dev/null
echo "== lidar link"; ip -4 -o addr show enP8p1s0 2>/dev/null | cut -c1-80; ping -c1 -W1 192.168.1.167 2>/dev/null | sed -n 2p
echo "== disk"; df -h /mnt/ssd | tail -1
