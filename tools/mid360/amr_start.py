#!/usr/bin/env python3
"""Start run_tank.sh detached, with Ctrl-C (SIGINT) working.

A background job from a non-interactive shell starts with SIGINT IGNORED, and
Python then never installs its KeyboardInterrupt handler, so the node could not
be stopped cleanly. Reset it to default before exec, and everything below
inherits a normal SIGINT."""
import os, signal, sys
signal.signal(signal.SIGINT, signal.SIG_DFL)
signal.signal(signal.SIGHUP, signal.SIG_IGN)
os.setsid()
os.chdir("/mnt/ssd/Megatron")
log = os.open("/mnt/ssd/tank_tmp/amr_run.log", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
os.dup2(log, 1); os.dup2(log, 2)
os.execv("./run_tank.sh", ["./run_tank.sh"] + sys.argv[1:])
