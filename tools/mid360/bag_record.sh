#!/bin/bash
# Record the Mid-360's raw data for one run, so FAST-LIO can be replayed
# offline against it. run_tank.sh --lidar mid360 calls this on every run.
#
#   bag_record.sh start OUT_DIR MINUTES LOG   prints the recorder's process
#                                             group id on stdout, exit 0
#   bag_record.sh stop PGID OUT_DIR           SIGINT, so the bag closes
#
# WHY IT EXISTS. drive_v3_2026-11-09_23-57-28 lost its position estimate
# from about 5:40 on, and nothing recorded the LiDAR or the IMU, so the slip
# could not be replayed through FAST-LIO to find out why (CLAUDE.md 48).
#
# Three things learned the hard way, all from CLAUDE.md 40.5:
#   - SIGINT closes a bag properly and a background job started from a
#     script IGNORES it, so the recorder is started in its own process group
#     with SIGINT restored, the way tools/mid360/mid360_drive.sh does.
#     `timeout` already catches SIGINT itself and starts its child with the
#     default, so the restore is the SECOND guard: it is what still works if
#     the time limit is ever taken out (tests/test_bag_record.py group 5).
#   - the .db3 must never be opened while it records ("database is locked"
#     killed a recorder), so it is confirmed by SIZE ONLY.
#   - a recording that stopped before the driving began looks exactly like
#     one that worked, so the time limit is printed where it starts.
#
# Start exit codes: 0 recording, 3 not enough disk, 4 never grew (stopped).
# Environment: MIN_FREE_GB (20), TOPICS ("/livox/lidar /livox/imu /Odometry").

set -u
MIN_FREE_GB=${MIN_FREE_GB:-20}
TOPICS=${TOPICS:-"/livox/lidar /livox/imu /Odometry"}
GROW_WAIT_S=${GROW_WAIT_S:-4}

size_of() { du -sb "$1" 2>/dev/null | cut -f1; }

case "${1:-}" in
start)
    out=$2; minutes=$3; log=$4
    parent=$(dirname "$out")
    mkdir -p "$parent" || { echo "cannot create $parent" >&2; exit 3; }
    free=$(df --output=avail -BG "$parent" 2>/dev/null | tail -1 | tr -dc 0-9)
    if [ -z "$free" ] || [ "$free" -lt "$MIN_FREE_GB" ]; then
        echo "only ${free:-?} GB free under $parent, want $MIN_FREE_GB" >&2
        exit 3
    fi
    # shellcheck disable=SC2086
    python3 -c "import os, signal, sys
signal.signal(signal.SIGINT, signal.SIG_DFL)
os.setsid()
fd = os.open(sys.argv[1], os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
os.dup2(fd, 1); os.dup2(fd, 2)
os.execvp(sys.argv[2], sys.argv[2:])" "$log" \
        timeout -s INT "$((minutes * 60))" ros2 bag record -o "$out" $TOPICS \
        </dev/null >/dev/null 2>&1 &
    pid=$!
    sleep "$GROW_WAIT_S"
    s1=$(size_of "$out"); sleep 2; s2=$(size_of "$out")
    if ! kill -0 "$pid" 2>/dev/null || [ -z "$s2" ] || [ "${s2:-0}" -le "${s1:-0}" ]; then
        echo "the recording did not grow (${s1:-none} -> ${s2:-none} bytes); see $log" >&2
        kill -INT -- -"$pid" 2>/dev/null
        sleep 1
        kill -KILL -- -"$pid" 2>/dev/null
        exit 4
    fi
    echo "$pid"
    ;;
stop)
    pgid=$2; out=${3:-}
    if kill -0 "$pgid" 2>/dev/null; then
        kill -INT -- -"$pgid" 2>/dev/null
        for _ in $(seq 1 30); do
            kill -0 "$pgid" 2>/dev/null || break
            sleep 0.5
        done
        if kill -0 "$pgid" 2>/dev/null; then
            kill -TERM -- -"$pgid" 2>/dev/null
            sleep 1
            kill -KILL -- -"$pgid" 2>/dev/null
            echo "  recording needed TERM: it may not have closed"
        fi
    fi
    if [ -n "$out" ] && [ -d "$out" ]; then
        mb=$(( $(size_of "$out") / 1048576 ))
        if [ -f "$out/metadata.yaml" ]; then
            echo "  recording closed cleanly: $out (${mb} MB)"
        else
            echo "  recording NOT closed (no metadata.yaml): $out (${mb} MB)."
            echo "  'ros2 bag reindex $out' rebuilds it."
        fi
    fi
    ;;
*)
    sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
    ;;
esac
