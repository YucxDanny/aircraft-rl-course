#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
if [[ $# == 0 ]]; then set -- base turn dapo constraint drgrpo; fi
bash "$here/setup.sh"
for variant in "$@"; do bash "$here/train.sh" "$variant"; done
