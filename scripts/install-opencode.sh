#!/bin/sh
set -eu

OPENCODE_VERSION="${OPENCODE_VERSION:-2.5.1}"
npm install --global "@opencode/cli@${OPENCODE_VERSION}"
opencode --version
opencode run --help >/dev/null
