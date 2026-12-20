#!/usr/bin/env bash

set -eo pipefail

WORKSPACE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

WORLD="$WORKSPACE/src/robotics_simulation/worlds/arena.wbt"

WEBOTS="${WEBOTS_HOME:-/mnt/d/Webots}/msys64/mingw64/bin/webots.exe"

if [[ ! -f "$WORLD" ]]; then
    echo "ERROR: Arena world not found."
    exit 1
fi

if [[ ! -f "$WEBOTS" ]]; then
    echo "ERROR: Webots executable not found."
    exit 1
fi

WINDOWS_WORLD="$(wslpath -w "$WORLD")"

echo "Opening Webots arena..."
echo "$WINDOWS_WORLD"

"$WEBOTS" "$WINDOWS_WORLD"
