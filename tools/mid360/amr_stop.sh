#!/bin/bash
# Stop the AMR the way Ctrl-C does, so the motors get their stop command.
# NEVER SIGTERM with the motors armed: the node has no handler for it, it dies
# without stopping them, and the board holds its last speed with no timeout.
p=$(ss -ltnpH "sport = :8080" | grep -o "pid=[0-9]*" | head -1 | cut -d= -f2)
if [ -z "$p" ]; then echo "nothing is holding :8080"; exit 0; fi
kill -INT "$p"
for i in $(seq 1 40); do
    if ! kill -0 "$p" 2>/dev/null; then
        echo "stopped cleanly"; sed "s/\x1b\[[0-9;]*m//g" /mnt/ssd/tank_tmp/amr_run.log | tail -6 | cut -c1-100; exit 0
    fi
    sleep 0.5
done
echo "STILL RUNNING after 20 s. Cut motor power."; exit 1
