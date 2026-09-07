#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 4 ]]; then
  echo 'Usage: extract-clip.sh SOURCE START_SECONDS DURATION_SECONDS OUTPUT.mp4' >&2
  exit 2
fi
ffmpeg -nostdin -hide_banner -loglevel error -n -ss "$2" -i "$1" -t "$3" -map 0:v:0 -map '0:a?' -c:v libx264 -crf 18 -c:a aac "$4"
