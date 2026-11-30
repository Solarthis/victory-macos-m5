//! Lighting / Mac-port translation & submission switches (from
//! `halfwave50/VIctory-macOS-halfwave50`), kept outside Windows-only modules so
//! their unit tests run natively as well as under Wine.

#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::OnceLock;

/// Whether a size query on a writable image asks for level 0 in every
/// program (`victory_shader::emit::Options::uav_size_level0`): only with
/// `VICTORY_UAV_SIZE_LEVEL0=1`. A comma-separated list of 16-hex shader hashes
/// (e.g. `07f451a14b13fecb` for `cascadeshadows_processing:CS_ComputeMinMax`)
/// turns it on for those programs only ([`uav_size_level0_for`]).
/// Default OFF because enabling globally causes TAA disocclusion speckles.
pub(crate) fn uav_size_level0() -> bool {
    uav_size_rule().0
}

/// Whether the program in `container` gets the level-0 size query.
pub(crate) fn uav_size_level0_for(container: &[u8]) -> bool {
    let (all, only) = uav_size_rule();
    *all || (!only.is_empty() && only.contains(&blake3::hash(container).to_hex()[..16].to_owned()))
}

fn uav_size_rule() -> &'static (bool, Vec<String>) {
    static RULE: OnceLock<(bool, Vec<String>)> = OnceLock::new();
    RULE.get_or_init(|| {
        let rule = uav_size(std::env::var("VICTORY_UAV_SIZE_LEVEL0").ok().as_deref());
        if rule.0 {
            tracing::info!(
                "VICTORY_UAV_SIZE_LEVEL0=1: size queries on writable images ask for level 0"
            );
        } else if !rule.1.is_empty() {
            tracing::info!(
                programs = ?rule.1,
                "VICTORY_UAV_SIZE_LEVEL0: size queries on writable images ask for level 0 in these programs only"
            );
        }
        rule
    })
}

/// `VICTORY_UAV_SIZE_LEVEL0`'s rule: `1` is every program; a comma list of
/// 16-digit shader hashes is those programs; anything else is off.
fn uav_size(value: Option<&str>) -> (bool, Vec<String>) {
    let value = value.unwrap_or_default().trim();
    if value == "1" {
        return (true, Vec::new());
    }
    let hashes: Vec<String> = value
        .split(',')
        .map(|h| h.trim().to_ascii_lowercase())
        .collect();
    if hashes
        .iter()
        .all(|h| h.len() == 16 && h.bytes().all(|b| b.is_ascii_hexdigit()))
    {
        (false, hashes)
    } else {
        (false, Vec::new())
    }
}

/// A switch's state: `0` off, `1` on, anything else (and unset) `default`.
pub(crate) fn setting(value: Option<&str>, default: bool) -> bool {
    match value {
        Some("0") => false,
        Some("1") => true,
        _ => default,
    }
}

/// Whether wave64 compute shaders walk `s_cbranch_execz` skips around
/// cross-half hand-overs so every lane arrives at the exchange barrier
/// (`VICTORY_HALVES_WALK=1`; default OFF). Fixes black bands in sunlit areas
/// (`CS_CalcRasterClassificationListCounts` / `Results`, `CS_ShadowRenderTiled*`).
pub(crate) fn halves_walk() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = setting(std::env::var("VICTORY_HALVES_WALK").ok().as_deref(), false);
        if on {
            tracing::info!(
                "VICTORY_HALVES_WALK=1: wave64 compute shaders walk skips around cross-half hand-overs where exact"
            );
        }
        on
    })
}

/// Whether cross-half reads in wave64 compute shaders that cannot exchange
/// fall back to half-local reads (`VICTORY_HALVES_LOCAL=1`; default OFF,
/// approximate by design).
pub(crate) fn halves_local() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = setting(std::env::var("VICTORY_HALVES_LOCAL").ok().as_deref(), false);
        if on {
            tracing::info!(
                "VICTORY_HALVES_LOCAL=1: unexchangeable cross-half reads answer from each 32-lane half"
            );
        }
        on
    })
}

/// Whether 33..=64-thread wave64 compute shaders with unsynced LDS that
/// cannot receive split-wave barriers translate anyway
/// (`VICTORY_HALVES_SHARED_LDS=1`; default OFF, approximate by design).
pub(crate) fn halves_shared_lds() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = setting(
            std::env::var("VICTORY_HALVES_SHARED_LDS").ok().as_deref(),
            false,
        );
        if on {
            tracing::info!(
                "VICTORY_HALVES_SHARED_LDS=1: wave64 single-wave LDS shaders translate without refusing unsynced LDS"
            );
        }
        on
    })
}

/// Whether a title copy recorded in a list keeps its order with the
/// commands before it that read what it changes, and the longest read
/// range looked at: only with `VICTORY_COPY_ORDER=split` (every range) or
/// `split:<bytes>` (ranges of at most so many bytes). Off by default.
pub(crate) fn copy_order_split() -> Option<usize> {
    #[cfg(test)]
    if tests::FORCED_COPY_ORDER.load(std::sync::atomic::Ordering::Relaxed) > 0 {
        return Some(usize::MAX);
    }
    static RULE: OnceLock<Option<usize>> = OnceLock::new();
    *RULE.get_or_init(|| {
        let rule = copy_order(std::env::var("VICTORY_COPY_ORDER").ok().as_deref());
        match rule {
            Some(usize::MAX) => tracing::info!(
                "VICTORY_COPY_ORDER=split: a title copy that changes what earlier commands of its submission read starts a new host submission"
            ),
            Some(bytes) => tracing::info!(
                bytes,
                "VICTORY_COPY_ORDER=split:<bytes>: a title copy that changes a range of at most so many bytes that earlier commands of its submission read starts a new host submission"
            ),
            None => {}
        }
        rule
    })
}

fn copy_order(value: Option<&str>) -> Option<usize> {
    match value?.trim().strip_prefix("split")? {
        "" => Some(usize::MAX),
        bound => bound.strip_prefix(':')?.parse().ok().filter(|&bytes| bytes > 0),
    }
}

/// Whether block-compressed host textures are made castable only to their
/// sRGB partner (`crate::resource::castable_metal`, VIctory-macOS #499 by
/// way of halfwave50 ce03256): Metal views block-compressed memory only in
/// its own compression and aborts the process (SIGABRT `0x80000101`) on a
/// view in another; Series 1.0.2.1 reuses BC5 memory as BC7 in the world
/// (seen on an M1 Max). Such memory then gets its own host texture, as on
/// hosts that refuse castable lists, and a copy that asked for a
/// same-family cast (BC5 UNORM as SNORM) no longer finds it in the list.
/// Only with `VICTORY_METAL_BC_CASTS=1` and under Wine (`wine`, asked only
/// then), read once (at the first colour host texture). Off by default, as
/// in halfwave50 (upstream has it on under Wine): no boot of ours has shown
/// the abort.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn metal_bc_casts(wine: impl FnOnce() -> bool) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let asked = bc_casts_rule(std::env::var("VICTORY_METAL_BC_CASTS").ok().as_deref());
        let on = asked && wine();
        if on {
            tracing::info!(
                "VICTORY_METAL_BC_CASTS=1: block-compressed host textures are castable only to their sRGB partner; \
                 memory viewed in another compression gets its own host texture"
            );
        } else if asked {
            tracing::warn!("VICTORY_METAL_BC_CASTS=1 does nothing outside Wine");
        }
        on
    })
}

/// `VICTORY_METAL_BC_CASTS`'s rule: on only for `1`.
fn bc_casts_rule(value: Option<&str>) -> bool {
    value.map(str::trim) == Some("1")
}

/// Whether a list's buffer barriers take the UAV writes since the last one
/// into its widened history in place (`crate::host::widened_in_place`,
/// VIctory-macOS #520 by way of halfwave50 fb315da): the old way copies the
/// whole history and the new writes into a list made for
/// `crate::widened::sync` at every barrier that has widened RGB32 views to
/// refresh (about 90,000 writes and 2 MB in hackgod's world frames, 50 to 90
/// ms a frame of growing and freeing heap blocks), and makes the lists of a
/// barrier's expanded writes again each time. In place, the buffers stay
/// with the list, and keep their room from one use to the next. The same
/// writes reach `sync` in the same order. Only with
/// `VICTORY_WIDENED_IN_PLACE=1`, read once (at the first barrier).
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn widened_in_place() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = in_place_rule(std::env::var("VICTORY_WIDENED_IN_PLACE").ok().as_deref());
        if on {
            tracing::info!(
                "VICTORY_WIDENED_IN_PLACE=1: buffer barriers take new UAV writes into the widened history without copying it"
            );
        }
        on
    })
}

/// `VICTORY_WIDENED_IN_PLACE`'s rule: on only for `1`.
fn in_place_rule(value: Option<&str>) -> bool {
    value.map(str::trim) == Some("1")
}

/// From ScarlettMac 4921b7e6: `VICTORY_TEXTURE_WORKERS`'s rule
/// (`crate::texture`'s worker threads): a count of 2 or more, at most the
/// CPUs, asks for that many; anything else (and unset) leaves the quarter
/// of the CPUs, four at most, as before. `None` where that is fewer than
/// two: the work runs on the submitting thread.
pub(crate) fn texture_workers(value: Option<&str>, cpus: usize) -> Option<usize> {
    let threads = match value.and_then(|v| v.trim().parse::<usize>().ok()) {
        Some(asked) if asked >= 2 => asked.min(cpus.max(1)),
        _ => (cpus / 4).clamp(1, 4),
    };
    (threads >= 2).then_some(threads)
}

/// From ScarlettMac 4921b7e6 by way of halfwave50 d33f936: whether a
/// submission's refresh of a buffer range none of whose pages the title
/// wrote since the host copy took them is left out (`VICTORY_SYNC_EPOCH=1`,
/// `crate::shadow::Shadow::synced`): `Shadow::update` would copy nothing
/// there, and asking costs the copy's locks and a place in the submission's
/// batch (a flush of four copies or more goes to `VICTORY_WIDE_REFRESH`'s
/// threads). Off (unset, `0`, or anything else): every request is
/// refreshed, as before. Read once, at the first refresh asked for.
/// (Upstream also turns it off under `VICTORY_FLIGHTS=1`, which this tree
/// does not have: every submission here waits for the one before.)
pub(crate) fn sync_epoch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = epoch(std::env::var("VICTORY_SYNC_EPOCH").ok().as_deref());
        if on {
            tracing::info!(
                "VICTORY_SYNC_EPOCH=1: a refresh of a buffer range no page of changed since the copy took it is left out"
            );
        }
        on
    })
}

/// [`sync_epoch`]'s rule: `1` turns it on; every other value leaves it off.
fn epoch(value: Option<&str>) -> bool {
    setting(value, false)
}

/// What a heap sync does with a slot it finds rewritten with a view of a
/// placed texture (`VICTORY_PLACED_AT_ONCE`, halfwave50 f298867 and c4a2248;
/// the one-frame black objects). Without it the slot is left null until a
/// shader has read it (`crate::descriptor::host::HostHeap::mirror`,
/// `later`): one submission of zeros for the draws that pick it by index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PlacedAtOnce {
    /// Unset, empty, `0` or anything else: as before.
    Off,
    /// `1`: the slot is made at once when the texture's host texture is
    /// made already (making the view then makes no texture, which is what
    /// the null rule spares).
    Made,
    /// `keep` (halfwave50's launcher default): as `1`, and a slot that held
    /// a host view keeps it until a shader has read the slot (the old
    /// texture for that submission instead of zeros; the title moving a
    /// texture leaves the same texels).
    Keep,
    /// `all`: every such slot is made at once, its texture made if it is
    /// not yet (the host textures the null rule spares: memory; upstream
    /// measured it 16 % slower at the boat, with a rare crash).
    All,
}

impl PlacedAtOnce {
    /// Whether a view whose host texture is made is made at once.
    pub(crate) fn made(self) -> bool {
        self != PlacedAtOnce::Off
    }
}

/// `VICTORY_PLACED_AT_ONCE`'s rule.
fn placed_rule(value: Option<&str>) -> PlacedAtOnce {
    match value.map(str::trim) {
        Some("1") => PlacedAtOnce::Made,
        Some("keep") => PlacedAtOnce::Keep,
        Some("all") => PlacedAtOnce::All,
        _ => PlacedAtOnce::Off,
    }
}

/// `VICTORY_PLACED_AT_ONCE`, read once ([`PlacedAtOnce`]).
pub(crate) fn placed_at_once() -> PlacedAtOnce {
    #[cfg(test)]
    if let Some(mode) = tests::PLACED_HERE.with(std::cell::Cell::get) {
        return mode;
    }
    static ON: OnceLock<PlacedAtOnce> = OnceLock::new();
    *ON.get_or_init(|| {
        let mode = placed_rule(std::env::var("VICTORY_PLACED_AT_ONCE").ok().as_deref());
        match mode {
            PlacedAtOnce::Off => {}
            PlacedAtOnce::Made => tracing::info!(
                "VICTORY_PLACED_AT_ONCE=1: heap slots rewritten with views of placed textures whose host texture is made are made at once, not left null until read"
            ),
            PlacedAtOnce::Keep => tracing::info!(
                "VICTORY_PLACED_AT_ONCE=keep: as =1, and a slot that showed a view keeps it until a shader reads the slot, not null"
            ),
            PlacedAtOnce::All => tracing::info!(
                "VICTORY_PLACED_AT_ONCE=all: every heap slot rewritten with a view of a placed texture is made at once, its texture made if need be"
            ),
        }
        mode
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::{
        PlacedAtOnce, bc_casts_rule, copy_order, epoch, in_place_rule, placed_rule, setting, texture_workers, uav_size,
    };

    pub(crate) static FORCED_COPY_ORDER: std::sync::atomic::AtomicUsize =
        std::sync::atomic::AtomicUsize::new(0);

    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) struct ForcedCopyOrder;

    #[cfg_attr(not(windows), allow(dead_code))]
    impl ForcedCopyOrder {
        pub(crate) fn on() -> ForcedCopyOrder {
            FORCED_COPY_ORDER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            ForcedCopyOrder
        }
    }

    impl Drop for ForcedCopyOrder {
        fn drop(&mut self) {
            FORCED_COPY_ORDER.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        }
    }

    thread_local! {
        /// `placed_at_once` on this thread, whatever the environment says
        /// ([`PlacedHere`]).
        pub(crate) static PLACED_HERE: std::cell::Cell<Option<PlacedAtOnce>> = const { std::cell::Cell::new(None) };
    }

    /// While it lives, `placed_at_once` is `mode` on this thread (halfwave50
    /// ea6ca28): for tests that assert what a heap sync does with a placed
    /// view under one rule, so that `VICTORY_PLACED_AT_ONCE` set for the
    /// suite does not change it. Threads a test spawns keep the suite's.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) struct PlacedHere(Option<PlacedAtOnce>);

    impl PlacedHere {
        #[cfg_attr(not(windows), allow(dead_code))]
        pub(crate) fn new(mode: PlacedAtOnce) -> Self {
            PlacedHere(PLACED_HERE.with(|here| here.replace(Some(mode))))
        }
    }

    impl Drop for PlacedHere {
        fn drop(&mut self) {
            PLACED_HERE.with(|here| here.set(self.0));
        }
    }

    #[test]
    fn a_placed_rule_pinned_here_holds_on_this_thread_only() {
        use super::placed_at_once;
        let outside = placed_at_once();
        {
            let _keep = PlacedHere::new(PlacedAtOnce::Keep);
            assert_eq!(placed_at_once(), PlacedAtOnce::Keep);
            {
                let _off = PlacedHere::new(PlacedAtOnce::Off);
                assert_eq!(placed_at_once(), PlacedAtOnce::Off);
            }
            assert_eq!(placed_at_once(), PlacedAtOnce::Keep, "the outer pin is back");
            assert_eq!(std::thread::spawn(placed_at_once).join().unwrap(), outside, "other threads keep theirs");
        }
        assert_eq!(placed_at_once(), outside);
    }

    #[test]
    fn placed_views_at_once_are_off_by_default() {
        for off in [None, Some(""), Some("0"), Some("yes"), Some("true"), Some("2"), Some("Keep"), Some("read")] {
            assert_eq!(placed_rule(off), PlacedAtOnce::Off, "{off:?}");
            assert!(!placed_rule(off).made());
        }
        assert_eq!(placed_rule(Some(" 1 ")), PlacedAtOnce::Made);
        assert_eq!(placed_rule(Some("keep")), PlacedAtOnce::Keep);
        assert_eq!(placed_rule(Some("all")), PlacedAtOnce::All);
        assert!([PlacedAtOnce::Made, PlacedAtOnce::Keep, PlacedAtOnce::All].iter().all(|m| m.made()));
        // Read once; the tests never set it.
        if std::env::var_os("VICTORY_PLACED_AT_ONCE").is_none() {
            assert_eq!(super::placed_at_once(), PlacedAtOnce::Off);
        }
    }

    #[test]
    fn the_epoch_skip_is_on_only_when_asked_for() {
        assert!(epoch(Some("1")));
        // Unset, `0`, or a word: every request refreshes, as before.
        for off in [None, Some(""), Some("0"), Some("2"), Some("on"), Some("yes")] {
            assert!(!epoch(off), "{off:?}");
        }
    }

    #[test]
    fn texture_workers_are_a_quarter_of_the_cpus_unless_asked_for() {
        for off in [None, Some(""), Some("0"), Some("1"), Some("many")] {
            assert_eq!(texture_workers(off, 18), Some(4), "{off:?}");
            assert_eq!(texture_workers(off, 14), Some(3), "{off:?}");
            assert_eq!(texture_workers(off, 10), Some(2), "{off:?}");
            assert_eq!(texture_workers(off, 8), Some(2), "{off:?}");
            assert_eq!(texture_workers(off, 4), None, "{off:?}");
            assert_eq!(texture_workers(off, 1), None, "{off:?}");
        }
        assert_eq!(texture_workers(Some("6"), 18), Some(6));
        assert_eq!(texture_workers(Some(" 6 "), 14), Some(6));
        assert_eq!(texture_workers(Some("64"), 14), Some(14));
        assert_eq!(texture_workers(Some("2"), 18), Some(2));
        // Two asked for on a one-CPU machine: none, as before.
        assert_eq!(texture_workers(Some("2"), 1), None);
    }

    #[test]
    fn widened_in_place_is_off_unless_it_is_1() {
        for off in [None, Some(""), Some("0"), Some("yes"), Some("2")] {
            assert!(!in_place_rule(off), "{off:?}");
        }
        assert!(in_place_rule(Some("1")) && in_place_rule(Some(" 1 ")));
    }

    #[test]
    fn metal_bc_casts_are_off_unless_it_is_1() {
        for off in [None, Some(""), Some("0"), Some("yes"), Some("2")] {
            assert!(!bc_casts_rule(off), "{off:?}");
        }
        assert!(bc_casts_rule(Some("1")) && bc_casts_rule(Some(" 1 ")));
    }

    #[test]
    fn the_copy_order_switch_is_split_with_an_optional_bound() {
        for off in [
            None,
            Some(""),
            Some("0"),
            Some("1"),
            Some("keep"),
            Some("split:"),
            Some("split:0"),
            Some("split:x"),
            Some("splits"),
        ] {
            assert_eq!(copy_order(off), None, "{off:?}");
        }
        assert_eq!(copy_order(Some("split")), Some(usize::MAX));
        assert_eq!(copy_order(Some(" split ")), Some(usize::MAX));
        assert_eq!(copy_order(Some("split:256")), Some(256));
        assert_eq!(copy_order(Some("split:65536")), Some(65536));
    }

    #[test]
    fn the_size_query_switch_is_all_programs_or_a_list_of_hashes() {
        assert_eq!(uav_size(None), (false, vec![]));
        assert_eq!(uav_size(Some("")), (false, vec![]));
        assert_eq!(uav_size(Some("0")), (false, vec![]));
        assert_eq!(uav_size(Some("1")), (true, vec![]));
        assert_eq!(uav_size(Some("yes")), (false, vec![]));
        let two = vec!["07f451a14b13fecb".to_owned(), "11eeb27c2d15980d".to_owned()];
        assert_eq!(uav_size(Some("07F451A14B13FECB, 11eeb27c2d15980d")), (false, two));
        assert_eq!(uav_size(Some("07f451a14b13fecb,1")), (false, vec![]));
    }

    #[test]
    fn a_switch_is_off_at_0_on_at_1_and_else_the_default() {
        for default in [false, true] {
            assert!(!setting(Some("0"), default));
            assert!(setting(Some("1"), default));
            assert_eq!(setting(None, default), default);
            assert_eq!(setting(Some(""), default), default);
            assert_eq!(setting(Some("yes"), default), default);
        }
    }
}
