//! The title's compute dispatches, counted for the draw cost line
//! (`VICTORY_DRAWCOST=1`; `VICTORY_DISPATCH_CENSUS=0` leaves them out): by
//! kind and group count, by how each one follows the dispatch before it in
//! its list (`crate::draw`, the state `VICTORY_DISPATCH_MERGE` reuses), and
//! per program, the ten most frequent with their sizes.
//!
//! The totals are draw cost counters (one per thread, no shared lines);
//! the per-program counts are a map per recording thread behind a lock of
//! its own, which only the frame line also takes.

#![cfg_attr(not(windows), allow(dead_code))]

use std::collections::HashMap;
use std::sync::Mutex;

use crate::drawcost::K;

/// Whether the census counts (the draw cost profile on, and
/// `VICTORY_DISPATCH_CENSUS` not `0`).
#[inline]
pub(crate) fn on() -> bool {
    crate::drawcost::on() && wanted()
}

fn wanted() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DISPATCH_CENSUS").as_deref() != Some(std::ffi::OsStr::new("0")))
}

/// How a dispatch follows the one before it in its host list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Follows {
    /// Not right after a dispatch of the list: another command came
    /// between, or it is the list's first.
    Other,
    /// Right after a dispatch of another pipeline.
    OtherPipeline,
    /// The same pipeline, other tables (or heaps, or other descriptors in
    /// the slots the program reads).
    OtherTables,
    /// The same pipeline, tables and descriptors; other root constants or
    /// root views.
    SameTables,
    /// The same pipeline, tables, descriptors, constants and views.
    SameState,
}

/// What a dispatch reused of the one before it (`VICTORY_DISPATCH_MERGE`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Reused {
    /// Bound afresh.
    None,
    /// Its tables (the mirrors, their views made readable), the rest bound.
    Tables,
    /// Everything: the host list holds what the last one bound.
    Full,
}

/// One dispatch, as the census counts it.
pub(crate) struct Dispatch<'a> {
    /// The host pipeline (its object), the key.
    pub(crate) pso: usize,
    pub(crate) name: &'a str,
    pub(crate) compute: Option<victory_shader::native::ComputeIo>,
    /// Group counts of a direct dispatch; None for an indirect one.
    pub(crate) groups: Option<(u32, u32, u32)>,
    /// An indirect one's records, and whether a count buffer bounds them.
    pub(crate) records: u32,
    pub(crate) counted: bool,
    pub(crate) follows: Follows,
    /// The same group counts as the dispatch before it (same state only).
    pub(crate) same_args: bool,
    pub(crate) reused: Reused,
    /// Time binding it, in draw cost ticks.
    pub(crate) ticks: u64,
}

impl Dispatch<'_> {
    /// Whether the program reads no group id: a dispatch of it does the
    /// same work in every group, so the same state's dispatches back to
    /// back are one dispatch of their groups together.
    fn group_free(&self) -> bool {
        self.compute.is_some_and(|io| io.system_sgprs().0.iter().all(Option::is_none))
    }
}

#[derive(Default)]
struct Entry {
    name: String,
    threads: [u32; 3],
    group_free: bool,
    direct: u64,
    indirect: u64,
    groups: u64,
    one_group: u64,
    records: u64,
    after_dispatch: u64,
    same_pso: u64,
    same_tables: u64,
    same_state: u64,
    reused: u64,
    ticks: u64,
}

type Map = HashMap<usize, Entry>;

/// Every thread's map (never freed: a thread's counts outlive it).
static ALL: Mutex<Vec<&'static Mutex<Map>>> = Mutex::new(Vec::new());

thread_local! {
    static MINE: std::cell::Cell<Option<&'static Mutex<Map>>> = const { std::cell::Cell::new(None) };
}

fn mine() -> &'static Mutex<Map> {
    MINE.with(|mine| {
        mine.get().unwrap_or_else(|| {
            let made: &'static Mutex<Map> = Box::leak(Box::default());
            ALL.lock().unwrap_or_else(|e| e.into_inner()).push(made);
            mine.set(Some(made));
            made
        })
    })
}

/// Counts one dispatch (the census is on).
pub(crate) fn count(d: &Dispatch<'_>) {
    use crate::drawcost::add;
    let group_free = d.group_free();
    match d.groups {
        Some((x, y, z)) => {
            let n = u64::from(x) * u64::from(y) * u64::from(z);
            add(
                match n {
                    0..=1 => K::DispOneGroup,
                    2..=8 => K::DispGroups8,
                    9..=64 => K::DispGroups64,
                    65..=512 => K::DispGroups512,
                    _ => K::DispGroupsMore,
                },
                1,
            );
            add(K::DispGroupsSum, n);
            if group_free {
                add(K::DispGroupFree, 1);
            }
        }
        None => {
            add(K::DispIndirectSingle, u64::from(d.records <= 1));
            add(K::DispIndirectCounted, u64::from(d.counted));
        }
    }
    if d.follows != Follows::Other {
        add(K::DispAfterDispatch, 1);
    }
    let same_pso = matches!(d.follows, Follows::OtherTables | Follows::SameTables | Follows::SameState);
    let same_tables = matches!(d.follows, Follows::SameTables | Follows::SameState);
    let same_state = d.follows == Follows::SameState;
    add(K::DispSamePso, u64::from(same_pso));
    add(K::DispSameTables, u64::from(same_tables));
    add(K::DispSameState, u64::from(same_state));
    add(K::DispSameArgs, u64::from(same_state && d.same_args));
    add(K::DispSummable, u64::from(same_state && d.groups.is_some() && group_free));
    match d.reused {
        Reused::None => {}
        Reused::Tables => add(K::DispReusedTables, 1),
        Reused::Full => add(K::DispReusedFull, 1),
    }
    let mut map = mine().lock().unwrap_or_else(|e| e.into_inner());
    let e = map.entry(d.pso).or_insert_with(|| Entry {
        name: d.name.to_owned(),
        threads: d.compute.map_or([0; 3], |io| io.threads),
        group_free,
        ..Default::default()
    });
    match d.groups {
        Some((x, y, z)) => {
            e.direct += 1;
            let n = u64::from(x) * u64::from(y) * u64::from(z);
            e.groups += n;
            e.one_group += u64::from(n <= 1);
        }
        None => {
            e.indirect += 1;
            e.records += u64::from(d.records);
        }
    }
    e.after_dispatch += u64::from(d.follows != Follows::Other);
    e.same_pso += u64::from(same_pso);
    e.same_tables += u64::from(same_tables);
    e.same_state += u64::from(same_state);
    e.reused += u64::from(d.reused != Reused::None);
    e.ticks += d.ticks;
}

/// The ten programs dispatched most since the last call, per frame over
/// `frames` frames (`rate`: draw cost ticks per second), as a part of the
/// frame line; empty when the census is off.
pub(crate) fn top(frames: f64, rate: f64) -> String {
    if !on() {
        return String::new();
    }
    let mut all: HashMap<usize, Entry> = HashMap::new();
    for map in ALL.lock().unwrap_or_else(|e| e.into_inner()).iter() {
        let mut map = map.lock().unwrap_or_else(|e| e.into_inner());
        for (pso, e) in map.drain() {
            let t = all.entry(pso).or_insert_with(|| Entry {
                name: e.name.clone(),
                threads: e.threads,
                group_free: e.group_free,
                ..Default::default()
            });
            t.direct += e.direct;
            t.indirect += e.indirect;
            t.groups += e.groups;
            t.one_group += e.one_group;
            t.records += e.records;
            t.after_dispatch += e.after_dispatch;
            t.same_pso += e.same_pso;
            t.same_tables += e.same_tables;
            t.same_state += e.same_state;
            t.reused += e.reused;
            t.ticks += e.ticks;
        }
    }
    let programs = all.len();
    let mut ranked: Vec<Entry> = all.into_values().collect();
    ranked.sort_unstable_by(|a, b| (b.direct + b.indirect).cmp(&(a.direct + a.indirect)).then_with(|| a.name.cmp(&b.name)));
    let pct = |part: u64, of: u64| if of > 0 { part as f64 * 100.0 / of as f64 } else { 0.0 };
    let shown: Vec<String> = ranked
        .iter()
        .take(10)
        .map(|e| {
            let n = e.direct + e.indirect;
            let hash = e.name.rsplit(' ').next().unwrap_or(&e.name).trim_end_matches(']');
            format!(
                "{hash} {:.1}/frame (direct {:.1} mean-groups {:.1} one-group {:.0}%, indirect {:.1} mean-records {:.1}) \
                 threads {}x{}x{} group-id {} after-dispatch {:.0}% same-pso {:.0}% same-tables {:.0}% \
                 same-state {:.0}% reused {:.0}% bind {:.1} us",
                n as f64 / frames,
                e.direct as f64 / frames,
                if e.direct > 0 { e.groups as f64 / e.direct as f64 } else { 0.0 },
                pct(e.one_group, e.direct),
                e.indirect as f64 / frames,
                if e.indirect > 0 { e.records as f64 / e.indirect as f64 } else { 0.0 },
                e.threads[0],
                e.threads[1],
                e.threads[2],
                if e.group_free { "no" } else { "yes" },
                pct(e.after_dispatch, n),
                pct(e.same_pso, n),
                pct(e.same_tables, n),
                pct(e.same_state, n),
                pct(e.reused, n),
                if n > 0 { e.ticks as f64 / rate * 1e6 / n as f64 } else { 0.0 },
            )
        })
        .collect();
    format!(" | dispatch programs {:.0}/period; top: {}", programs, shown.join("; "))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn io(rsrc2: u32) -> victory_shader::native::ComputeIo {
        victory_shader::native::ComputeIo { rsrc2, threads: [64, 1, 1] }
    }

    fn dispatch(compute: Option<victory_shader::native::ComputeIo>) -> Dispatch<'static> {
        Dispatch {
            pso: 1,
            name: "[compute 0123456789abcdef]",
            compute,
            groups: Some((1, 1, 1)),
            records: 0,
            counted: false,
            follows: Follows::SameState,
            same_args: true,
            reused: Reused::None,
            ticks: 0,
        }
    }

    #[test]
    fn a_program_without_group_id_sgprs_is_group_free() {
        // COMPUTE_PGM_RSRC2 bits 7-9 enable the group id SGPRs (x, y, z).
        assert!(dispatch(Some(io(0))).group_free());
        assert!(dispatch(Some(io(1 << 10))).group_free(), "the group info SGPR is not an id");
        assert!(!dispatch(Some(io(1 << 7))).group_free());
        assert!(!dispatch(Some(io(1 << 9))).group_free());
        assert!(!dispatch(None).group_free(), "unknown programs are not merged");
    }
}
