#!/usr/bin/env bash
# Installs the C toolchains of `[bootstrap.packages]` in mise.toml on a CI runner.
#
# Workaround (issue #26): `apt-get update` sometimes stops in the middle of a download from the
# Ubuntu mirror of the GitHub runners and never ends. On 2026-12-14, five jobs waited from 15
# minutes to two hours. Each try has a time limit of 300 s, and the script tries three times.
# Remove the loop when these stops no longer occur.
set -euo pipefail

for attempt in 1 2 3; do
  # -k 10: kill apt-get if it does not stop 10 s after SIGTERM.
  if timeout -k 10 300 sudo apt-get update; then
    break
  fi
  if [ "$attempt" -eq 3 ]; then
    echo "apt-get update failed or timed out three times in a row" >&2
    exit 1
  fi
  echo "apt-get update failed or did not end in 300 s: try $((attempt + 1)) of 3" >&2
done
mise bootstrap packages apply --yes
