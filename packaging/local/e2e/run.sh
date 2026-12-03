#!/bin/bash
# run.sh <binary> <meeting folder>...   Isolated end-to-end transcription test.
# Work dir: keep the path short, the app's socket path must stay under 108 chars.
S=${E2E_DIR:-/tmp/mr-e2e}
HERE=$(dirname "$(readlink -f "$0")")
mkdir -p $S
BIN=$1; shift
export REAL_RUNTIME=/run/user/1000
COPIES=$(python3 $HERE/prepare.py $S/home "$@") || exit 1
export HOME=$S/home XDG_CONFIG_HOME=$S/home/.config XDG_DATA_HOME=$S/home/.local/share \
  XDG_STATE_HOME=$S/home/.local/state XDG_CACHE_HOME=$S/home/.cache XDG_RUNTIME_DIR=$S/r \
  WAYLAND_DISPLAY=$REAL_RUNTIME/wayland-1 PULSE_SERVER=unix:$REAL_RUNTIME/pulse/native \
  GGML_VK_VISIBLE_DEVICES=1 MEETING_RECORDER_DEBUG=1
rm -rf $S/r; mkdir -m 700 $S/r
unset DBUS_SESSION_BUS_ADDRESS AT_SPI_BUS_ADDRESS
export S BIN COPIES HERE
dbus-run-session -- bash -c '
  dbus-daemon --config-file=/usr/share/defaults/at-spi2/accessibility.conf --address=unix:path=$S/r/a11y --fork
  export AT_SPI_BUS_ADDRESS=unix:path=$S/r/a11y
  /usr/lib/at-spi2-registryd & 
  sleep 1
  IFS=$'"'"'\n'"'"' read -r -d "" -a M <<< "$COPIES"
  python3 $HERE/drive.py "$BIN" "${M[@]}" ; code=$?
  pkill -f "^$BIN" ; pkill -f "[a]ddress=unix:path=$S/r/a11y"; kill %1 2>/dev/null
  exit $code' 2> $S/app.log
