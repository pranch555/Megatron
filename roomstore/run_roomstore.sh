#!/bin/sh
# Start the room render service on the DGX.
#
#   ssh dgx@100.84.99.64
#   cd /home/dgx/code && ./roomstore/run_roomstore.sh
#
# Detached, so it survives the ssh session that started it:
#
#   ssh -f dgx@100.84.99.64 "cd /home/dgx/code && setsid ./roomstore/run_roomstore.sh \
#       > /home/dgx/rooms/serve.log 2>&1 < /dev/null"
#
# Stop it:   ssh dgx@100.84.99.64 'pkill -f "m roomstore.*serve"'
#
# NOTE THE PATTERN. `pkill -f "roomstore serve"` does NOT match, because the
# command line is `python -u -m roomstore --root ... serve ...` and the two
# words are not adjacent. That mismatch left an old process holding the port
# and the replacement died with EADDRINUSE, which reads like a busy port and
# is really a stop command that stopped nothing.
#
# RS_HOST defaults to this box's TAILSCALE address, not 0.0.0.0 and not
# loopback. That is a deliberate middle: a phone on the tailnet can reach it,
# and nothing on the LAN or on any other interface can. Set RS_HOST=127.0.0.1
# for loopback only and reach it through an ssh tunnel, or RS_HOST=0.0.0.0 to
# open every interface, which the service prints a large warning about.
#
# The token is a shared secret in /home/dgx/rooms/.token, created on first run.
# It is NOT authentication - roomstore/server.py's docstring says exactly what
# it is and is not. The tailnet is the access control.
set -e
cd "$(dirname "$0")/.."

ROOT="${RS_ROOT:-/home/dgx/rooms}"
PY="${RS_PYTHON:-/home/dgx/splat/venv/bin/python}"

if [ ! -f "$ROOT/.token" ]; then
    mkdir -p "$ROOT"
    # 18 random bytes is 144 bits. base64 with the punctuation stripped leaves
    # 24 characters that survive being typed into a phone and pasted into a URL.
    head -c 18 /dev/urandom | base64 | tr -d '=+/' > "$ROOT/.token"
    chmod 600 "$ROOT/.token"
    echo "wrote a new token to $ROOT/.token"
fi

# python -u, because the banner and every later print go to a log file rather
# than a terminal, and a buffered log that only appears when the process dies
# is the least useful kind.
exec "$PY" -u -m roomstore --root "$ROOT" serve \
    --host "${RS_HOST:-100.84.99.64}" \
    --port "${RS_PORT:-8777}" \
    --token "$(cat "$ROOT/.token")" \
    --preload room2 --preload room1 \
    "$@"
