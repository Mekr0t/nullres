#!/usr/bin/env bash
# One `nullres paper run` on a server, logged to data/paper/task.log. For cron,
# on a machine whose clock is UTC:
#
#     3,13,23 */4 * * * /home/USER/projects/nullres-paper/scripts/paper_run.sh
#
# Three tries inside the 30 minutes in which a decision still counts as on time.
# A run that finds nothing new changes nothing, and bars missed while the server
# was down are made up by the next run.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
mkdir -p data/paper
{
    echo "--- $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
    nice -n 10 .venv/bin/python -m nullres paper run
    code=$?
    [ "$code" -eq 0 ] || echo "exit code $code"
} >> data/paper/task.log 2>&1
exit "$code"
