#!/usr/bin/env sh
set -eu
SUMUWUZE_ROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
exec "${SUMUWUZE_PYTHON:-python3}" "$SUMUWUZE_ROOT/scripts/bootstrap.py" "$@"
