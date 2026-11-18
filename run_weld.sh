#!/usr/bin/env bash
#
# run_weld.sh - the whole weld capture with one command.
#
#   ./run_weld.sh                 stop-and-shoot every 45 deg (the default)
#   ./run_weld.sh --lidar l2      which LiDAR the base starts. Default mid360,
#                                 the Livox Mid-360, the only one fitted since
#                                 2026-11-02 (main CLAUDE.md 40, 44.1)
#   ./run_weld.sh --wheels        force the LiDAR-off base even if the link is up
#   ./run_weld.sh --stop-every 30 anything else goes to weld_orbit_run.py and
#                                 overrides the defaults below (--approach,
#                                 --mark and the rest pass straight through)
#
# Starts, in order, and waits for each to be ready:
#
#   0. the FRONTEND on :8090: `twin_server.py` from /mnt/ssd/Megatron, the
#      doors page at / and the warehouse, weld and room twins (CLAUDE.md
#      29-33). It needs nothing from the AMR, so it comes up first. One
#      already answering is reused and left running; run_tank.sh, when it
#      starts below, finds this one and reuses it rather than starting a
#      second.
#   1. the AMR base on :8080. With the LiDAR's network link up (and, for the
#      Mid-360, the sensor answering at 192.168.1.167): the full robot stack,
#      `run_tank.sh --lidar mid360 --drive` in /mnt/ssd/Megatron (LiDAR,
#      FAST-LIO, control node, the twins), so the AMR stops for obstacles and
#      can be sent goals. Main's run_tank.sh starts NO LiDAR unless told
#      (`--lidar none`, its default since 2026-11-02), so the model is always
#      named here. With the link down: `weld_base.py`, wheel odometry, and
#      NOTHING stops it for obstacles. One already answering on :8080 is
#      reused and left running on exit, whatever it was started with.
#   2. the gimbal server on the Pi, over `ssh pi5`, if it is not running.
#   3. weld_orbit_run.py, in the foreground: click the weld on its live page
#      (:8092), press Start.
#
# And beside them the REVIEW page on :8094 (`weld_review.py`): every picture
# a lap takes, as it is taken, checked by the weld defect model, with the
# lap's live view, Start and a latched STOP on the same page. It starts after
# the frontend and stops after the base, like the frontend.
#
# When a lap ends (or Ctrl-C ends it) you are asked whether to run another;
# the base stays up in between (the LiDAR stack takes a minute to start).
# Answer q, or press Ctrl-C at that prompt, to stop everything. Started with
# no terminal (in the background) it does not ask: the next lap comes up on
# the page straight away and waits for Start, so the page never goes dark.
#
# THE BASE IS STOPPED WITH SIGINT, NEVER SIGTERM. control_node_v3 writes its
# confirmed motor stop only on KeyboardInterrupt; a SIGTERM ends it without
# one, and the motor board holds its last speed command forever (CLAUDE.md
# 16.12). Background jobs of a script normally IGNORE SIGINT, which would make
# it undeliverable, so job control is switched on (set -m): each job then has
# its own process group and receives the signal like a terminal Ctrl-C.

set -uo pipefail
set -m

HERE=/mnt/ssd/Megatron-weld
MAIN=/mnt/ssd/Megatron
PY=/mnt/ssd/tank_venv/bin/python
# Both LiDARs use the Jetson's one Ethernet port. The Mid-360 sits at
# 192.168.1.167 on it, this end 192.168.1.50 (main run_tank.sh, MID360s_config.json).
LIDAR_IF=enP8p1s0
MID360_IP=192.168.1.167
LOGS=/mnt/ssd/weld_captures
STAMP=$(date +%Y-%m-%d_%H-%M-%S)
PI=pi5

# 45 deg (8 views) at 0.15 m/s between stops, Pranav 2026-10-06: "drive a
# little faster and space out the images... weld wont need too many angles".
# 0.15 is weld_base.py's speed cap. --stop-every 30 for 12 views.
ORBIT_ARGS=(--mode orbit --stop-every 45 --transit-speed 0.15 --exposure-us 8000 --gain-db 40)
FORCE_WHEELS=0
LIDAR_MODEL=mid360
WANTS_APPROACH=0
# --wheels and --lidar are this script's; everything else is weld_orbit_run.py's.
while [ $# -gt 0 ]; do
    case "$1" in
        --wheels)   FORCE_WHEELS=1 ;;
        --lidar)    LIDAR_MODEL="${2:-}"; [ $# -gt 1 ] && shift ;;
        --lidar=*)  LIDAR_MODEL="${1#--lidar=}" ;;
        *)          [ "$1" = "--approach" ] && WANTS_APPROACH=1
                    ORBIT_ARGS+=("$1") ;;
    esac
    shift
done
case "$LIDAR_MODEL" in
    mid360|l2) ;;
    *) echo "run_weld.sh: --lidar takes mid360 (the default) or l2, got '$LIDAR_MODEL'." \
            "For no LiDAR at all, use --wheels."
       exit 2 ;;
esac

red() { printf '\033[31m%s\033[0m\n' "$*"; }
grn() { printf '\033[32m%s\033[0m\n' "$*"; }
ylw() { printf '\033[33m%s\033[0m\n' "$*"; }
step() { printf '\n\033[1m==== %s\033[0m\n' "$*"; }

BASE_PID=""
BASE_KIND=""
BASE_LOG=""
# How long the base gets to exit after SIGINT, in 0.5 s ticks. weld_base.py
# exits in ~2 s. run_tank.sh --lidar mid360 first closes its recording
# (bag_record.sh escalates a recorder that ignores SIGINT after 15 s), then
# stops FAST-LIO and the driver and sleeps 2 s, so 15 s would report a stack
# that is still closing normally as stuck.
BASE_STOP_TICKS=30
TWIN_PID=""
TWIN_LOG=""
REVIEW_PID=""
REVIEW_LOG=""
cleanup() {
    trap - INT TERM EXIT
    if [ -n "$BASE_PID" ] && kill -0 "$BASE_PID" 2>/dev/null; then
        step "stopping the $BASE_KIND (SIGINT, so it writes its motor stop)"
        kill -INT -"$BASE_PID" 2>/dev/null
        for _ in $(seq 1 "$BASE_STOP_TICKS"); do
            kill -0 "$BASE_PID" 2>/dev/null || break
            sleep 0.5
        done
        if kill -0 "$BASE_PID" 2>/dev/null; then
            red "  the $BASE_KIND did not exit in $((BASE_STOP_TICKS / 2)) s; it is still running (pid $BASE_PID)."
            red "  If the AMR is moving, press STOP on http://<this machine>:8080/ or cut power."
        else
            grn "  stopped. Its log: $BASE_LOG"
        fi
    fi
    # The frontend AFTER the base: the motors come first.
    if [ -n "$TWIN_PID" ] && kill -0 "$TWIN_PID" 2>/dev/null; then
        step "stopping the frontend (twin_server.py)"
        kill -INT -"$TWIN_PID" 2>/dev/null
        for _ in $(seq 1 10); do
            kill -0 "$TWIN_PID" 2>/dev/null || break
            sleep 0.5
        done
        kill -0 "$TWIN_PID" 2>/dev/null && kill -TERM -"$TWIN_PID" 2>/dev/null
        grn "  stopped. Its log: $TWIN_LOG"
    fi
    if [ -n "$REVIEW_PID" ] && kill -0 "$REVIEW_PID" 2>/dev/null; then
        step "stopping the review page (weld_review.py)"
        kill -INT -"$REVIEW_PID" 2>/dev/null
        for _ in $(seq 1 10); do
            kill -0 "$REVIEW_PID" 2>/dev/null || break
            sleep 0.5
        done
        kill -0 "$REVIEW_PID" 2>/dev/null && kill -TERM -"$REVIEW_PID" 2>/dev/null
        grn "  stopped. Its log: $REVIEW_LOG"
    fi
}
trap 'cleanup; exit 130' INT TERM
trap cleanup EXIT

state_ok() {   # the base answers, in a state that lets the wheels move
    curl -s -m 1 http://127.0.0.1:8080/api/state 2>/dev/null \
        | grep -o '"safety": *{[^}]*}' | grep -q '"state": *"ok"'
}
answers() {
    curl -s -m 1 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/api/state \
        2>/dev/null | grep -q 200
}
lidar_ready() {   # 0 when the chosen LiDAR can be started; else LINK_WHY says why
    local carrier
    carrier=$(cat "/sys/class/net/$LIDAR_IF/carrier" 2>/dev/null || echo 0)
    if [ "$carrier" != "1" ]; then
        LINK_WHY="LiDAR link DOWN ($LIDAR_IF carrier ${carrier:-?})"
        return 1
    fi
    if [ "$LIDAR_MODEL" = mid360 ]; then
        # run_tank.sh refuses to start when the Mid-360 does not answer, and
        # it needs about 20 s after power-on: give it that here, so a sensor
        # still booting is waited for rather than swapped for wheel odometry.
        for _ in $(seq 1 20); do
            ping -c 1 -W 1 "$MID360_IP" >/dev/null 2>&1 && return 0
            printf '\r  waiting for the Mid-360 to answer at %s ... ' "$MID360_IP"
            sleep 1
        done
        printf '\n'
        LINK_WHY="the link is up but the Mid-360 does not answer at $MID360_IP (powered? it needs ~20 s after power-on)"
        return 1
    fi
    return 0
}
holder() {     # "pid command" of whatever listens on a port
    local pid
    pid=$(ss -ltnpH "sport = :$1" 2>/dev/null | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2)
    [ -n "$pid" ] && ps -o pid=,args= -p "$pid" | cut -c1-90
}

# ------------------------------------------------------------------ checks
step "checks"
if ss -ltnH "sport = :8092" 2>/dev/null | grep -q .; then
    red "  port 8092 (the live page) is in use by: $(holder 8092)"
    red "  stop it first (lens_view.py or an earlier orbit hold the camera too)."
    exit 1
fi
grn "  camera page port 8092 free"

# ------------------------------------------------------------------ 0. frontend
step "0/3  the frontend: doors and twins on :8090"
twins_up() {
    curl -s -m 1 -o /dev/null -w '%{http_code}' http://127.0.0.1:8090/api/links \
        2>/dev/null | grep -q 200
}
if twins_up; then
    grn "  already running, reused and left running on exit: $(holder 8090)"
elif ss -ltnH "sport = :8090" 2>/dev/null | grep -q .; then
    ylw "  port 8090 is held by something else ($(holder 8090)); no frontend. The AMR is not affected."
else
    TWIN_LOG="$LOGS/twin_server_$STAMP.log"
    (cd "$MAIN" && exec "$PY" -u twin_server.py --port 8090 \
        --console http://127.0.0.1:8080) > "$TWIN_LOG" 2>&1 < /dev/null &
    TWIN_PID=$!
    for _ in $(seq 1 30); do twins_up && break; sleep 0.5; done
    if twins_up; then
        grn "  up, pid $TWIN_PID, log $TWIN_LOG"
    else
        ylw "  did not come up (the AMR is not affected). Last lines of its log:"
        tail -8 "$TWIN_LOG" | sed 's/^/    /'
    fi
fi

# ------------------------------------------------------------------ 0b. review
step "0b   the review page on :8094: every picture, checked by the defect model"
review_up() {
    curl -s -m 1 -o /dev/null -w '%{http_code}' http://127.0.0.1:8094/api/laps \
        2>/dev/null | grep -q 200
}
if review_up; then
    grn "  already running, reused and left running on exit: $(holder 8094)"
elif ss -ltnH "sport = :8094" 2>/dev/null | grep -q .; then
    ylw "  port 8094 is held by something else ($(holder 8094)); no review page. The AMR is not affected."
else
    REVIEW_LOG="$LOGS/weld_review_$STAMP.log"
    (cd "$HERE" && exec "$MAIN/gpu_python.sh" -u "$HERE/weld_review.py") \
        > "$REVIEW_LOG" 2>&1 < /dev/null &
    REVIEW_PID=$!
    for _ in $(seq 1 30); do review_up && break; sleep 0.5; done
    if review_up; then
        grn "  up, pid $REVIEW_PID, log $REVIEW_LOG (the model loads behind it)"
    else
        ylw "  did not come up (the AMR is not affected). Last lines of its log:"
        tail -8 "$REVIEW_LOG" | sed 's/^/    /'
    fi
fi

# ------------------------------------------------------------------ 1. base
step "1/3  the AMR base on :8080"
if answers; then
    BASE_KIND="(reused)"
    grn "  already running, reused and left running on exit: $(holder 8080)"
elif ss -ltnH "sport = :8080" 2>/dev/null | grep -q .; then
    red "  port 8080 is held by something that is not an AMR base: $(holder 8080)"
    exit 1
else
    LINK_WHY=""
    if [ "$FORCE_WHEELS" -eq 0 ] && lidar_ready; then
        BASE_KIND="robot stack (run_tank.sh --lidar $LIDAR_MODEL --drive)"
        BASE_LOG="$LOGS/run_tank_$STAMP.log"
        grn "  LiDAR ($LIDAR_MODEL) answers: starting the full stack. It stops for obstacles."
        (cd "$MAIN" && exec ./run_tank.sh --lidar "$LIDAR_MODEL" --drive) \
            > "$BASE_LOG" 2>&1 < /dev/null &
        BASE_PID=$!
        BASE_STOP_TICKS=80
        if [ "$LIDAR_MODEL" = mid360 ]; then
            # LONGER THAN run_tank.sh's OWN GIVE-UP, so its own message is the
            # one shown, not a timeout here (it exiting is caught below at
            # once). It restarts the driver and FAST-LIO up to MID360_TRIES 6
            # times until the pose is under 100 ms old; one try that fails at
            # every gate costs 40 (IMU) + 60 (FAST-LIO init) + 45 (/Odometry)
            # + 6 (pose age probe) + 4 (stop) = 155 s, so 6 x 155 = 930 s, plus
            # ~90 s of preflight, the level check, the recorder and the node
            # loading the policy. A clean first try is about a minute.
            limit=1080
        else
            limit=240
        fi
    else
        BASE_KIND="wheel-odometry base (weld_base.py)"
        BASE_LOG="$LOGS/weld_base_$STAMP.log"
        if [ "$FORCE_WHEELS" -eq 1 ]; then
            ylw "  --wheels: LiDAR off by request."
        else
            ylw "  $LINK_WHY: wheel odometry instead."
        fi
        red "  NOTHING STOPS THE AMR FOR OBSTACLES. Clear ~0.8 m round the weld."
        if [ "$WANTS_APPROACH" -eq 1 ]; then
            red "  --approach needs the LiDAR: weld_base.py takes no goals, so the AMR"
            red "  cannot drive itself to the weld on this base."
        fi
        (cd "$HERE" && exec "$PY" -u weld_base.py) > "$BASE_LOG" 2>&1 < /dev/null &
        BASE_PID=$!
        limit=20
    fi
    echo "  pid $BASE_PID, log $BASE_LOG"
    start=$SECONDS
    until state_ok; do
        if ! kill -0 "$BASE_PID" 2>/dev/null; then
            red "  the base exited while starting. Last lines of its log:"
            tail -20 "$BASE_LOG" | sed 's/\x1b\[[0-9;]*m//g; s/^/    /'
            BASE_PID=""
            exit 1
        fi
        if [ $((SECONDS - start)) -ge "$limit" ]; then
            red "  not ready after ${limit} s. Last lines of its log:"
            tail -20 "$BASE_LOG" | sed 's/\x1b\[[0-9;]*m//g; s/^/    /'
            exit 1
        fi
        # The base's own latest step (e.g. "1/3  Livox Mid-360 driver (try 2
        # of 6)"), so a slow start says where it is rather than just counting.
        where=$(grep -a '====' "$BASE_LOG" 2>/dev/null | tail -1 \
                | sed 's/\x1b\[[0-9;]*m//g; s/^ *==== *//' | cut -c1-50)
        printf '\r\033[K  waiting for it to be ready ... %ds  %s' $((SECONDS - start)) "$where"
        sleep 1
    done
    printf '\r'
    grn "  ready after $((SECONDS - start)) s"
fi

# ------------------------------------------------------------------ 2. gimbal
step "2/3  the gimbal server on the Pi"
# [g]: so the pattern cannot match the remote shell running this very pgrep.
if ssh -o BatchMode=yes -o ConnectTimeout=6 "$PI" 'pgrep -f "[g]imbal_server.py"' \
        >/dev/null 2>&1; then
    grn "  running"
else
    ylw "  not running (or the Pi did not answer): starting it"
    ssh -o BatchMode=yes -o ConnectTimeout=6 "$PI" \
        'cd ~/megatron_bench && nohup python3 gimbal_server.py --port /dev/ttyAMA0 --bind "tcp://*:5557" > gimbal_server.log 2>&1 < /dev/null &' \
        >/dev/null 2>&1
    sleep 3
    if ssh -o BatchMode=yes -o ConnectTimeout=6 "$PI" 'pgrep -f "[g]imbal_server.py"' \
            >/dev/null 2>&1; then
        grn "  started"
    else
        red "  could not start it. On the Pi: cd ~/megatron_bench && python3 gimbal_server.py --port /dev/ttyAMA0 --bind 'tcp://*:5557'"
        exit 1
    fi
fi

# ------------------------------------------------------------------ pages
IP=$(ip -4 -o addr 2>/dev/null | awk '{print $4}' | cut -d/ -f1 \
     | grep -v -E '^(127\.|172\.1[78]\.|192\.168\.123\.|192\.168\.1\.50$|100\.)' | head -1)
# (192.168.1.50 is this end of the Mid-360's cable, as 192.168.123.x was the
# L2's: no laptop can reach the pages there.)
[ -n "$IP" ] || IP=localhost
step "the pages (open them on your laptop)"
echo "  doors and twins     http://$IP:8090/"
if [ "$BASE_KIND" = "wheel-odometry base (weld_base.py)" ]; then
    echo "  STOP button         http://$IP:8080/   (the LiDAR is off, so no AMR map today)"
else
    echo "  AMR map and STOP    http://$IP:8080/"
fi
echo "  weld live view      http://$IP:8092/   (click the weld, press Start)"
echo "  weld review         http://$IP:8094/   (every picture and the model's boxes; Start and STOP too)"

# ------------------------------------------------------------------ 3. orbit
while true; do
    # A STOP (the review page's, or the base's own STOP page) latches the
    # base's estop and the lap aborts on it. The next lap would be refused
    # MANUAL and exit at once, over and over, each leaving an empty lap folder,
    # so wait here for Clear stop instead.
    if answers && ! state_ok; then
        ylw "  the AMR base is STOPPED (latched): Clear stop on :8094 or :8080 and the next lap comes up"
        until state_ok || ! answers; do sleep 1; done
    fi
    step "3/3  the weld orbit: open the live page, click the weld, press Start"
    echo "  STOP button: http://$IP:8080/"
    echo "  Ctrl-C ends this lap; then answer q to stop everything."
    (cd "$HERE" && exec "$PY" -u weld_orbit_run.py "${ORBIT_ARGS[@]}")
    echo
    run=$(ls -td "$LOGS"/orbit_* 2>/dev/null | head -1)
    [ -n "$run" ] && echo "  run folder: $run"
    # TO THE DGX, lossless (weld_send.py): the lap folder as captured, every
    # file's SHA-256 checked on the DGX. Now, while the AMR is stopped, so the
    # upload cannot slow the gimbal's link during a lap. Only with a
    # destination saved (weld_send.py --to USER@HOST:/path once).
    if [ -n "$run" ] && [ -f "$HERE/weld_send.json" ]; then
        step "sending the lap to the DGX (as captured, checked bit for bit there)"
        "$PY" -u "$HERE/weld_send.py" "$run" \
            || ylw "  not sent; the lap stays here. Later: $PY $HERE/weld_send.py --new"
    fi
    if [ -t 0 ]; then
        read -r -p "Run another lap? Enter = yes, q then Enter = stop everything: " ans || ans=q
        case "$ans" in q|Q|quit|n|N|no) break ;; esac
    else
        # No terminal to ask (started in the background): keep the page up by
        # starting the next lap, which waits for a click and Start on the page
        # like this one did. Stop everything with: kill -INT <this script>.
        echo "  no terminal to ask: the next lap is ready on the page (it waits for Start)"
        sleep 2
    fi
done
