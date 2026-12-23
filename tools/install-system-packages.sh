#!/usr/bin/env bash
# Installs the C toolchains of `[bootstrap.packages]` in mise.toml on a CI runner.
#
# Workarounds (issue #26) for the Ubuntu mirror of the GitHub runners, which is sometimes slow:
#
# 1. `apt-get update` sometimes stops in the middle of a download and never ends. On 2026-12-14,
#    five jobs waited from 15 minutes to two hours. Each try has a time limit of 300 s, and the
#    script tries three times. Remove the loop when these stops no longer occur.
# 2. The packages are about 263 MB, and one download took 16 minutes. If APT_ARCHIVES_DIRECTORY
#    is set, apt keeps the downloaded .deb files in this directory and reads them from it, so that
#    the caller can cache it (see .github/actions/install-system-packages). The directory is not
#    /var/cache/apt/archives, because the runner image may delete the files of that one after
#    each installation (`docker-clean` in /etc/apt/apt.conf.d). Remove this when the mirror is fast.
# 3. The script ends by itself after TIME_LIMIT_SECONDS (default 1020), counted from its start.
#    The installation stops, but apt has moved each complete download to the directory of item 2.
#    The caller can save these files, so that the next run goes on from them. The limit is below
#    the 20 minutes of the CI step: the script ends before GitHub stops the step, so the step
#    still writes the outputs that the save step reads. Each wait of `apt-get update`
#    counts in the limit, and the installation always gets at least 60 s.
#
# The script does not install the packages that Ubuntu only recommends. The Arm C library
# recommends the Arm C++ library (libstdc++-arm-none-eabi-newlib, 487 MB), and nothing in this
# repository compiles C++ for Arm. If a build needs a recommended package, name it in mise.toml.
#
# Usage: [APT_ARCHIVES_DIRECTORY=<directory>] [TIME_LIMIT_SECONDS=<seconds>] \
#          tools/install-system-packages.sh
set -euo pipefail

echo 'APT::Install-Recommends "false";' \
  | sudo tee /etc/apt/apt.conf.d/99nanoglia-recommends > /dev/null

if [ -n "${APT_ARCHIVES_DIRECTORY:-}" ]; then
  sudo install -d -m 755 "$APT_ARCHIVES_DIRECTORY"
  # apt downloads in `partial` as the user `_apt`, and moves a complete file one level up.
  if id _apt > /dev/null 2>&1; then
    sudo install -d -o _apt -g root -m 700 "$APT_ARCHIVES_DIRECTORY/partial"
  fi
  # `Binary::apt::...` overrides the setting of `docker-clean` for the `apt` command.
  sudo tee /etc/apt/apt.conf.d/99nanoglia-archives > /dev/null << CONFIGURATION
Dir::Cache::Archives "$APT_ARCHIVES_DIRECTORY";
APT::Keep-Downloaded-Packages "true";
Binary::apt::APT::Keep-Downloaded-Packages "true";
CONFIGURATION
  # Show what the runner image does, for the log.
  ls /etc/apt/apt.conf.d
  apt-config dump | grep -i -E 'archives|keep-downloaded' || true
fi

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

remaining=$((${TIME_LIMIT_SECONDS:-1020} - SECONDS))
if [ "$remaining" -lt 60 ]; then
  remaining=60
fi
# -k 10: kill mise if it does not stop 10 s after SIGTERM.
timeout -k 10 "$remaining" mise bootstrap packages apply --yes || {
  status=$?
  echo "mise bootstrap packages apply failed or did not end in $remaining s (status $status)" >&2
  exit "$status"
}
