#!/bin/sh
set -eu

OMNIROUTE_VERSION="${OMNIROUTE_VERSION:-3.8.56}"
npm install --global "omniroute@${OMNIROUTE_VERSION}"
command -v omniroute >/dev/null 2>&1
printf 'Installed omniroute@%s (%s)\n' "$OMNIROUTE_VERSION" "$(command -v omniroute)"
