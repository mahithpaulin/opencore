#!/bin/sh
set -eu

if [ -z "${OPENCORE_SHIFT:-}" ]; then
    printf '%s\n' "OPENCORE_SHIFT must be set to 1, 2, 3, or 4" >&2
    exit 2
fi
case "$OPENCORE_SHIFT" in
    1|2|3|4) ;;
    *)
        printf '%s\n' "OPENCORE_SHIFT must be 1, 2, 3, or 4" >&2
        exit 2
        ;;
esac
if [ "${OPENCORE_DRY_RUN:-false}" = "true" ]; then
    exec python -m agent.cli run --shift "$OPENCORE_SHIFT" --dry-run
fi
if [ "${OPENCORE_CONTINUOUS:-false}" = "true" ]; then
    exec python -m agent.cli run --shift "$OPENCORE_SHIFT" --continuous
fi
exec python -m agent.cli run --shift "$OPENCORE_SHIFT"
