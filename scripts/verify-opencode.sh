#!/bin/sh
set -eu

if ! command -v opencode >/dev/null 2>&1; then
    printf '%s\n' "opencode is not installed" >&2
    exit 2
fi
opencode --version
opencode run --help >/dev/null
