# The play recipe for GTA VI 1.0.2.1 (Series S) on this Mac, VIctory under CrossOver Wine and D3DMetal,
# and its pre-boot self-check. Sourced, not run, by tools/macos/victory.sh (sh) and mactrack2/run.sh (zsh):
#
#   play_recipe_defaults DIR         sets every switch below that is unset or empty; DIR is the folder
#                                    whose cache/ holds the title's wide-store lists. Also exports
#                                    CARGO_TARGET_DIR=DIR/targets/<lane> when LANE (or VICTORY_LANE)
#                                    is set and CARGO_TARGET_DIR is unset.
#   play_recipe_check EXE [CONSOLE]  prints PASS or FAIL per required switch for booting EXE; returns 1
#                                    if any line fails
#
# A value already set (environment, or run.sh K=V) wins over the default, and the check then fails unless
# it is the proven one. To turn a switch off for an A/B arm, set it to 0 (unset now means on) and boot
# with VICTORY_SELFCHECK=0.

# NAME VALUE what-it-is-for: the defaults, and what the check requires. The proof of each is in
# field-intel.md and the opus-*.md lane reports.
play_recipe_switches() {
    cat <<'EOF'
VICTORY_NO_HANG_WATCHDOG 1 the title kills itself on a slow world load
VICTORY_FAULT_TRACKING 1 off by default under Rosetta
VICTORY_ATOMIC_LOCKS 1 verified boot set
VICTORY_ATOMIC_LOCK_ROUNDS 1 verified boot set
VICTORY_STEP_OVER pool a full entity pool must not end the run
VICTORY_RT_MISS 1 rays miss, builder and skinning dispatches skipped
LEONIDA_STANDIN_LIGHT 1 stand-in indirect light
VICTORY_SRL_BUDGET_US 10000 the intro prestream starves at the title's 500 us
VICTORY_POOL_DELAY 1 freed entity pool slots held back
VICTORY_GC_DELAY 1 freed managed-heap blocks held back
VICTORY_GC_GUARD 1 bad managed-heap free lists skipped
VICTORY_PATCH_CLZERO 1 clzero loops native, about 2000 fewer traps a frame
VICTORY_SYNC_FINE 1 heap-record sync
VICTORY_SYNC_IN_PLACE 1 heap-record sync
VICTORY_SPANS_QUICK 1 heap-record sync
VICTORY_HEAP_SYNC_BEHIND 1 heap-record sync begun behind the submission
VICTORY_WC_NO_BACK 1 copy-back 78 to 35 ms a frame
VICTORY_WC_NO_BACK_MIN_KB 1024 small read-back results still come back
VICTORY_JOIN_QUEUES 1 fewer host submissions
VICTORY_VIEW_CACHE 1 host views copied instead of remade
VICTORY_SLOT_BATCH 1 table slot steps under fewer locks
VICTORY_MIRROR_STAGED 1 views made outside the slot lock
VICTORY_MADE_STRIPES 1 striped slot lock
VICTORY_KEEP_AFTER 1 retire replaced descriptor resources after unlocking
VICTORY_VIEWED_STRIPES 1 stripe locks for bound resource views
VICTORY_VIEW_LOCAL 1 cache immutable views without taking the view table lock
VICTORY_PUMP_ON_RETIRE 1 test held work after every retired submission (-7.0 ms heavy, 3 runs)
VICTORY_SOFT_VIEWS copies book-only views: -90% alias mapping, -65k protects (pages-soft)
VICTORY_CLAMP_WINDOW 1 batch inline indirect clamps into one pass
VICTORY_SMALL_LOOSE_WINDOWS 1 narrower loose-window lookups
VICTORY_COALESCE_SUBMIT 1 gather the title's submissions
VICTORY_NARROW_DESCRIPTOR_SYNC 1 narrow the descriptor sync
VICTORY_WIDE_REFRESH 1 spread refreshes over threads
VICTORY_FSR4 720p Series S FSR4 720p preset
VICTORY_UPSCALER 6 title's own upscaler
VICTORY_RENDER_SCALE 0.5 half render scale
VICTORY_PRESENT_MAX 1280x720 720p present
VICTORY_EXACT_PAGES 1 copies take the page list of the view they are cut from
VICTORY_EXACT_BATCH 1 copies registered in batches by a registrar thread
VICTORY_EXACT_KEEP 1 given-up copies released in batches
VICTORY_UPLOAD_POOL 1 list upload memory reused, not allocated per call (VMLOCK: -40 ms)
VICTORY_SUBMIT_AHEAD 1 fences complete without a thread waiting; next sync under previous GPU work (-35 ms at 4k)
VICTORY_PREPARE_CACHE 1 title draw prep 915 to 729 ms
VICTORY_DESCRIPTOR_AS_DATA 1 descriptor read only as data translates (acc-ab: 0 failed draws)
VICTORY_PLACED_AT_ONCE keep a rewritten placed slot keeps its old view until read
VICTORY_VIEW_INDEX_RECENT 1048576 bound the ownerless-view dedup index (ram-views)
VICTORY_FLICKER_WATCH 1 count null reads and kept held views (log lines only)
VICTORY_PREPARE_KEEP 1 a prepare keeps its copy instead of remaking it
VICTORY_PROTECT_OWN 1 copy-back writes through the runtime view, no protect call
VICTORY_PROTECT_MARK 1 mark pages that shaders changed instead of re-protecting
VICTORY_PROTECT_KNOWN 1 skip protection for pages already known
VICTORY_EXACT_OUTSIDE 1 exact copy boundaries outside a page, fewer overlap copies
VICTORY_RAM_LOW 0.30 give host textures up below 30% free: 3-9% every bucket (ram2)
VICTORY_RAM_FREE 0.40 ...until 40% is, the mark the title never reaches on its own
VICTORY_GPU_BUDGET_MB 3072 a 3 GB card keeps the heap off the compressor
EOF
}

# A Windows path as the Mac path behind it (Z: is /, C: the prefix's drive_c).
play_recipe_host_path() {
    case $1 in
    [Zz]:*) printf '%s' "${1#??}" | tr '\\' / ;;
    [Cc]:*) printf '%s/drive_c%s' "${WINEPREFIX-}" "$(printf '%s' "${1#??}" | tr '\\' /)" ;;
    *) printf '%s' "$1" ;;
    esac
}

# A Mac path as Wine's Z: drive names it.
play_recipe_win_path() {
    printf 'Z:%s' "$1" | tr / '\\'
}

play_recipe_target_dir() {
    : "${VICTORY_TARGETS_DIR:=$1/targets}"
    export VICTORY_TARGETS_DIR
    if [ -z "${CARGO_TARGET_DIR:-}" ] && [ -n "${LANE:-${VICTORY_LANE:-}}" ]; then
        CARGO_TARGET_DIR="$VICTORY_TARGETS_DIR/${LANE:-$VICTORY_LANE}"
    fi
    if [ -n "${CARGO_TARGET_DIR:-}" ]; then
        export CARGO_TARGET_DIR
    fi
}

play_recipe_defaults() {
    play_recipe_target_dir "$1"
    while read -r _pr_name _pr_value _pr_note; do
        eval "[ -n \"\${$_pr_name:-}\" ] || $_pr_name=\$_pr_value"
        export "$_pr_name"
    done <<EOF
$(play_recipe_switches)
EOF
    # The account picker: Enter (A) advances it; Y only asks for a user again and the screen stays.
    : "${VICTORY_PICKER_KEY:=Enter}"
    export VICTORY_PICKER_KEY
    # The title's 256-bit stores split into halves (Rosetta cannot resume one faulting in its second
    # page): the lists cargo xtask wide-stores made for the exe and its DLLs.
    if [ -z "${VICTORY_PATCH_WIDE:-}" ] && [ -s "$1/cache/wide-sites.txt" ]; then
        VICTORY_PATCH_WIDE=$(play_recipe_win_path "$1/cache/wide-sites.txt")
        export VICTORY_PATCH_WIDE
    fi
    if [ -z "${VICTORY_PATCH_WIDE_DIR:-}" ] && [ -d "$1/cache/wide-dlls" ]; then
        VICTORY_PATCH_WIDE_DIR=$(play_recipe_win_path "$1/cache/wide-dlls")
        export VICTORY_PATCH_WIDE_DIR
    fi
}

_pr_pass() {
    _pr_passed=$((_pr_passed + 1))
    printf '  PASS  %s\n' "$1"
}

_pr_fail() {
    _pr_failed=$((_pr_failed + 1))
    printf '  FAIL  %s  <- %s\n' "$1" "$2"
}

# Whether the exe being checked reads the switch at all: its name is in the binary.
_pr_exe_reads() {
    [ -z "$_pr_exe" ] || LC_ALL=C grep -q -a -F -- "$1" "$_pr_exe"
}

play_recipe_check() {
    _pr_exe=$(play_recipe_host_path "$1")
    _pr_passed=0
    _pr_failed=0
    printf 'play recipe self-check (VICTORY_SELFCHECK=0 skips it)\n'
    if [ -f "$_pr_exe" ]; then
        _pr_pass "exe $_pr_exe"
        if ! LC_ALL=C grep -q -a -F -- 'using precompiled 64-thread shader' "$_pr_exe"; then
            printf '  WARN  exe built without VICTORY_HELPER_DXC: the slower one-thread argument clamp\n'
        fi
    else
        _pr_fail "exe $_pr_exe" "not found"
        _pr_exe=
    fi
    if [ -n "${WINE-}" ]; then
        if [ -x "$WINE" ]; then _pr_pass "Wine $WINE"; else _pr_fail "Wine $WINE" "not found"; fi
    fi
    if [ -n "${VICTORY_GAME_DIR-}" ]; then
        _pr_game=$(play_recipe_host_path "$VICTORY_GAME_DIR")
        if [ -f "$_pr_game/game_scarlett_master.exe" ]; then
            _pr_pass "VICTORY_GAME_DIR (game_scarlett_master.exe there)"
        else
            _pr_fail "VICTORY_GAME_DIR=$VICTORY_GAME_DIR" "no game_scarlett_master.exe there"
        fi
    fi
    if [ $# -ge 2 ]; then
        if [ "$2" = series-s ]; then
            _pr_pass "console series-s"
        else
            _pr_fail "console ${2:-<unset>}" "needs series-s, the console every proven run used"
        fi
    fi

    while read -r _pr_name _pr_value _pr_note; do
        eval "_pr_got=\${$_pr_name-}"
        if [ "$_pr_got" != "$_pr_value" ]; then
            _pr_fail "$_pr_name=${_pr_got:-<unset>}" "needs $_pr_value: $_pr_note"
        elif ! _pr_exe_reads "$_pr_name"; then
            _pr_fail "$_pr_name=$_pr_value" "this exe never reads it (stale build: deploy main, or pass EXE=)"
        else
            _pr_pass "$_pr_name=$_pr_value"
        fi
    done <<EOF
$(play_recipe_switches)
EOF

    case ${VICTORY_LOCKSTEP-} in
    '' | 1 | all) _pr_pass "VICTORY_LOCKSTEP=${VICTORY_LOCKSTEP:-<unset: all>}" ;;
    *) _pr_fail "VICTORY_LOCKSTEP=$VICTORY_LOCKSTEP" "needs unset or all: 0 or a list gave flat silhouettes" ;;
    esac

    _pr_list=$(play_recipe_host_path "${VICTORY_PATCH_WIDE-}")
    if [ -z "$_pr_list" ] || [ ! -f "$_pr_list" ] || [ ! -s "$_pr_list" ]; then
        _pr_fail "VICTORY_PATCH_WIDE=${VICTORY_PATCH_WIDE:-<unset>}" "needs the exe's wide-store list"
    elif ! _pr_exe_reads VICTORY_PATCH_WIDE; then
        _pr_fail "VICTORY_PATCH_WIDE" "this exe never reads it (stale build)"
    else
        _pr_pass "VICTORY_PATCH_WIDE ($(($(wc -l <"$_pr_list"))) sites)"
    fi
    _pr_dir=$(play_recipe_host_path "${VICTORY_PATCH_WIDE_DIR-}")
    _pr_lists=0
    if [ -n "$_pr_dir" ] && [ -d "$_pr_dir" ]; then
        _pr_lists=$(($(find "$_pr_dir/" -maxdepth 1 -name '*.txt' -size +0 | wc -l)))
    fi
    if [ "$_pr_lists" -eq 0 ]; then
        _pr_fail "VICTORY_PATCH_WIDE_DIR=${VICTORY_PATCH_WIDE_DIR:-<unset>}" "needs the title DLLs' wide-store lists"
    elif ! _pr_exe_reads VICTORY_PATCH_WIDE_DIR; then
        _pr_fail "VICTORY_PATCH_WIDE_DIR" "this exe never reads it (stale build)"
    else
        _pr_pass "VICTORY_PATCH_WIDE_DIR ($_pr_lists DLL lists)"
    fi

    _pr_first=$(printf '%s' "${VICTORY_KEYS-}" | tr ',' '\n' | tr -d ' \t' | sort -t: -k1,1n | grep . | head -n 1)
    if [ "${VICTORY_PICKER_KEY-}" != Enter ]; then
        _pr_fail "picker key ${VICTORY_PICKER_KEY:-<unset>}" "needs Enter: Y leaves the account picker up"
    elif [ "${_pr_first#*:}" = Y ] || [ "${_pr_first#*:}" = y ]; then
        _pr_fail "VICTORY_KEYS=$VICTORY_KEYS" "presses Y first: Y leaves the account picker up, use Enter"
    else
        _pr_pass "picker key Enter"
    fi

    # Settings that undo parts of the recipe.
    if [ -n "${VICTORY_HEAP_SYNC_AT_SUBMIT+x}" ] && [ "$VICTORY_HEAP_SYNC_AT_SUBMIT" != 0 ]; then
        _pr_fail "VICTORY_HEAP_SYNC_AT_SUBMIT=$VICTORY_HEAP_SYNC_AT_SUBMIT" "with _BEHIND it waits ~100 ms a frame: unset it"
    else
        _pr_pass "VICTORY_HEAP_SYNC_AT_SUBMIT off"
    fi
    case ${VICTORY_WAVE32-} in
    '' | 0) _pr_pass "VICTORY_WAVE32 off" ;;
    *) _pr_fail "VICTORY_WAVE32=$VICTORY_WAVE32" "turns lockstep off: unset it" ;;
    esac
    if [ -n "${VICTORY_PATCH_MASKED+x}" ]; then
        _pr_fail "VICTORY_PATCH_MASKED=$VICTORY_PATCH_MASKED" "replaces the automatic masked-store fixes: unset it"
    else
        _pr_pass "VICTORY_PATCH_MASKED unset"
    fi
    case ${VICTORY_POOL_SCALE-unset} in
    unset | [2-8]) _pr_pass "VICTORY_POOL_SCALE ${VICTORY_POOL_SCALE:-<unset: 2>}" ;;
    *) _pr_fail "VICTORY_POOL_SCALE=$VICTORY_POOL_SCALE" "turns the larger entity pools off: unset it" ;;
    esac

    if [ "$_pr_failed" -eq 0 ]; then
        printf 'self-check: PASS (%s of %s)\n' "$_pr_passed" "$_pr_passed"
        return 0
    fi
    printf 'self-check: FAIL (%s of %s)\n' "$_pr_failed" "$((_pr_passed + _pr_failed))"
    return 1
}
