#!/bin/bash
# Stop leftover test processes. Run from this file only: a pattern typed on a
# command line matches the shell that typed it.
list() { ps -eo pid,cmd | grep -E "[l]ivox_ros_driver2_node|[f]astlio_mapping|[r]os2 launch|[r]os2 bag|[l]aunch livox|[l]aunch fast_lio" | grep -v lw_clean; }
echo "before: $(list | wc -l)"
for sig in INT TERM KILL; do for p in $(list | awk "{print \$1}"); do kill -$sig $p 2>/dev/null; done; sleep 3; done
echo "after: $(list | wc -l)"
set +u; source /mnt/ssd/tank_ros_ws/tank_env.sh >/dev/null 2>&1
fastdds shm clean 2>&1 | tail -1 | cut -c1-90
echo "shm files left: $(ls /dev/shm | grep -c fastrtps)"
