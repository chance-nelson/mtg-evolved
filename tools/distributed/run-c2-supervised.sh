#!/usr/bin/env bash
# Restart-loop wrapper for the bare-metal C2 server.
#
#   ./run-c2-supervised.sh python3 tools/distributed/c2_server.py --db ... [args]
#
# Why: the server's tick-loop watchdog exits(1) after 20 consecutive
# "database is locked" failures (~5 min at the default 15s tick) — a write-lock
# stall does not self-heal (2026-12-13: 4.5h of silent stalls, reads fine, all
# writes 500ing). The loop brings the server back; SQLite WAL is crash-safe and
# expired leases requeue on their own, so a restart costs at most the games
# whose results were mid-submission.
#
# The loop stops on a deliberate stop: exit code 0, 130 (SIGINT) or 143
# (SIGTERM). Any other exit (watchdog, crash) restarts after 2s.
set -u
while true; do
    "$@"
    code=$?
    case $code in
        0|130|143) echo "[supervisor] c2 exited code=$code — stopping" >&2; exit $code ;;
    esac
    echo "[supervisor] c2 exited code=$code — restarting in 2s" >&2
    sleep 2
done