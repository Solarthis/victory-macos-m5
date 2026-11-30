#!/bin/sh
# Builds VIctory for Windows and runs it on macOS under CrossOver Wine with
# Apple's D3DMetal. Arguments go to victory.exe, for example:
#   tools/macos/victory.sh config
#   tools/macos/victory.sh run --execute <path to the game's executable>
# WINE defaults to the Wine that tools/macos/build-crossover-wine.sh builds:
# this checkout's own (target/wine-cx), else the one behind the space-free
# link in ~/Library/Caches/victory-macos. Every checkout's setup points that
# link at its own target/ (a fleet task's too), so it names whichever ran
# setup last; only the build needs it.
# VICTORY_DIAGNOSTICS=1 builds with the diagnostics feature (debug logs,
# black-frame reports, frame capture and the other debugging switches).
# A title boot (run --execute) takes the play recipe (play-recipe.sh): each
# proven switch defaults on, and a self-check refuses to boot (exit 3) if one
# is missing. VICTORY_SELFCHECK=0 boots anyway; VICTORY_DRY=1 prints the check
# and the environment, builds and boots nothing.
set -e
cd "$(dirname "$0")/../.."
ROOT="$PWD"
TARGET=x86_64-pc-windows-gnullvm
export PATH="/opt/homebrew/opt/rustup/bin:$PATH"
if [ -z "${WINE:-}" ]; then
    WINE="$ROOT/target/wine-cx/bin/wine"
    [ -x "$WINE" ] || WINE="$HOME/Library/Caches/victory-macos/target/wine-cx/bin/wine"
fi
[ -x "$WINE" ] || { echo "no Wine at $WINE: run tools/macos/build-crossover-wine.sh first" >&2; exit 1; }
[ -d "$(dirname "$WINE")/../lib/external/D3DMetal.framework" ] || {
    echo "D3DMetal is missing: copy the redist/lib folder of Apple's evaluation environment over $(dirname "$WINE")/../lib" >&2
    exit 1
}
# The 64-thread argument clamp is compiled at build time with the DXC that
# D3DMetal ships: CrossOver's own compiler refuses it, and without it the
# one-thread form runs instead. A VICTORY_HELPER_DXC already set wins.
DXC_LIB="$(dirname "$WINE")/../lib/external/D3DMetal.framework/Versions/A/Resources/libdxcompiler.dylib"
if [ -z "${VICTORY_HELPER_DXC:-}" ] && [ -f "$DXC_LIB" ]; then
    # A build product of this checkout, as its target/ holds them.
    helper="$ROOT/target/dxc-d3dmetal"
    mkdir -p "$ROOT/target"
    if [ ! -x "$helper" ] || [ tools/macos/dxc-d3dmetal.sh -nt "$helper" ]; then
        sh tools/macos/dxc-d3dmetal.sh "$helper" || helper=
    fi
    if [ -n "$helper" ]; then
        export DXC_LIB VICTORY_HELPER_DXC="$helper"
    fi
fi
boot=
console=
if [ "${1-}" = run ]; then
    previous=
    for arg in "$@"; do
        [ "$arg" = --execute ] && boot=1
        [ "$previous" = --console ] && console=$arg
        case $arg in --console=*) console=${arg#--console=} ;; esac
        previous=$arg
    done
fi
if [ -n "$boot" ] && [ "${VICTORY_DRY:-0}" != 0 ]; then
    : # a dry run builds nothing
elif [ "${VICTORY_DIAGNOSTICS:-0}" = 1 ]; then
    cargo build --quiet --release -p victory --features diagnostics --target "$TARGET"
else
    cargo build --quiet --release -p victory --target "$TARGET"
fi
# Ask Cargo where it built the executable, including any configured target directory.
metadata=$(cargo metadata --format-version 1 --no-deps)
target_dir=$(printf '%s\n' "$metadata" | /usr/bin/plutil -extract target_directory raw -o - -)
export WINEPREFIX="${WINEPREFIX:-$ROOT/target/wineprefix-play}"
# The wineserver reads this once at startup. A server already running for
# this prefix retains its original setting until it exits.
export VICTORY_VIEWTREE="${VICTORY_VIEWTREE:-0}"
export WINEDEBUG="${WINEDEBUG:--all}"
export WINEDLLOVERRIDES="mscoree,mshtml=;winedbg.exe=d;d3d12,d3d12core,dxgi=b${WINEDLLOVERRIDES:+;$WINEDLLOVERRIDES}"
# Rosetta tells the game about AVX and AVX2, which it may check for.
export ROSETTA_ADVERTISE_AVX=1
# D3DMetal says only on standard error that it made an over-limit mesh
# pipeline a no-op. Where that goes to a file, VIctory is told which, and
# reads it back (VICTORY_HOST_LOG).
if [ -z "${VICTORY_HOST_LOG:-}" ] && [ -f /dev/stderr ]; then
    host_log=$(lsof -a -p $$ -d 2 -Fn 2>/dev/null | sed -n 's/^n//p')
    if [ -f "$host_log" ]; then
        VICTORY_HOST_LOG="Z:$(printf '%s' "$host_log" | tr / '\\')"
        export VICTORY_HOST_LOG
    fi
fi
exe="$target_dir/$TARGET/release/victory.exe"
if [ -n "$boot" ]; then
    . "$ROOT/tools/macos/play-recipe.sh"
    # The wide-store lists sit in the cache/ two folders up (mactrack2's trees).
    play_recipe_defaults "$(cd "$ROOT/../.." && pwd)"
    check=0
    if [ "${VICTORY_SELFCHECK:-1}" = 0 ]; then
        echo "play recipe self-check skipped (VICTORY_SELFCHECK=0)" >&2
    else
        # The console is checked where the arguments name it.
        play_recipe_check "$exe" ${console:+"$console"} >&2 || check=1
    fi
    if [ "${VICTORY_DRY:-0}" != 0 ]; then
        env | grep -E '^(VICTORY|LEONIDA|WINE|ROSETTA|DXC_LIB=)' | sort
        echo "would run: $WINE $exe $*"
        [ "$check" = 0 ] || exit 3
        exit 0
    fi
    if [ "$check" != 0 ]; then
        echo "victory.sh: not booting. Fix the FAIL lines, or VICTORY_SELFCHECK=0." >&2
        exit 3
    fi
    echo "At the account picker press Enter (A); Y does nothing there." >&2
fi
exec "$WINE" "$exe" "$@"
