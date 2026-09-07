#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 3 ]]; then
  echo 'Usage: extract-frame.sh SOURCE SECONDS OUTPUT.png' >&2
  exit 2
fi
ffmpeg -nostdin -hide_banner -loglevel error -n -ss "$2" -i "$1" -map 0:v:0 -frames:v 1 "$3"
