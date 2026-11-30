//! Indirect execution's arguments, bounded before the GPU reads them. The
//! title's own compute passes write most of them; a pass we drop or
//! translate wrongly leaves whatever the memory held, and a draw of four
//! billion vertices or a dispatch past the host's limits runs until the
//! host resets the display driver. So every record is clamped on the GPU,
//! just before its execution, by a compute shader of ours (HLSL compiled by
//! the system's compiler; a 5.1 shader with its root signature inside).
//!
//! Each list also has a budget (2^27 vertex instances or threads, groups
//! counted as 64 threads, mesh groups as 128): records past it run empty,
//! so a list of thousands of garbage records cannot run for seconds
//! either.
//!
//! With a count buffer ExecuteIndirect runs only the first min(max, count)
//! records, so the clamp reads the count word and stops there: the maximum
//! can be far above the count, and the records between never run.
//!
//! shortcut: the bounds (2^24 vertices, 2^26 vertex instances, 65,535
//! groups per dimension except in x where [`widest`] allows more, 2^20
//! per dispatch, one-dimensional mesh dispatches, the budget) cut
//! legitimate work beyond them; raise them if the title needs more.

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::s;

use std::sync::atomic::{AtomicU64, Ordering};

use crate::host::{HostList, host, transition, uav_barrier};

/// Whether indirect argument clamps without an earlier conflicting GPU write
/// in the same host list are hoisted into the list's prelude as a single
/// compute batch (`VICTORY_BATCH_CLAMPS=0` disables and clamps inline).
pub(crate) fn batch_clamps_enabled_value(value: Option<&std::ffi::OsStr>) -> bool {
    value != Some(std::ffi::OsStr::new("0"))
}

#[cfg(test)]
std::thread_local! {
    static TEST_BATCH_CLAMPS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_batch_clamps<R>(enabled: bool, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            TEST_BATCH_CLAMPS.with(|c| c.set(self.0));
        }
    }
    let previous = TEST_BATCH_CLAMPS.with(|c| c.replace(Some(enabled)));
    let _restore = Restore(previous);
    f()
}

pub(crate) fn batch_clamps_enabled() -> bool {
    #[cfg(test)]
    if let Some(enabled) = TEST_BATCH_CLAMPS.with(|c| c.get()) {
        return enabled;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        batch_clamps_enabled_value(std::env::var_os("VICTORY_BATCH_CLAMPS").as_deref())
    })
}

/// Whether an indirect execution whose clamp would stay inline only
/// because of what its host list recorded before an earlier inline clamp
/// moves the title list on to a new host list first, so that its clamp,
/// and those of the executions after it, run in that list's prelude
/// instead of as a compute dispatch between draws
/// (`VICTORY_CLAMP_CUTS`: `1` on, `abK` with the draw cost profile's A/B
/// schedule, off by default).
pub(crate) fn clamp_cuts_enabled() -> bool {
    static ON: std::sync::OnceLock<crate::drawcost::Experiment> = std::sync::OnceLock::new();
    ON.get_or_init(|| {
        crate::drawcost::Experiment::parse(std::env::var("VICTORY_CLAMP_CUTS").ok().as_deref(), false)
    })
    .on()
}

/// How many inline clamps in a row a run of indirect executions takes
/// before [`clamp_cuts_enabled`] cuts the host list
/// (`VICTORY_CLAMP_CUT_AFTER`, 4 by default): a new host list costs about
/// what three or four inline clamps do (`drawcost_bench`).
pub(crate) fn clamp_cut_after() -> u32 {
    static AFTER: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *AFTER.get_or_init(|| {
        std::env::var("VICTORY_CLAMP_CUT_AFTER").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(4)
    })
}

/// Whether a GPU write holds an indirect clamp inline (or keeps a cut from
/// helping) only once the title has recorded a barrier or a pipeline sync
/// after it (`VICTORY_CLAMP_EPOCHS`: `1` on, `abK` with the draw cost
/// profile's A/B schedule, off by default). A title orders a write before a
/// later indirect execution's read of its records only so; a draw whose
/// shaders write through the heap (an unknown write) then holds back no
/// clamp of the draws after it up to the next barrier
/// (`crate::host::WriteHazard`).
pub(crate) fn clamp_epochs_enabled() -> bool {
    static ON: std::sync::OnceLock<crate::drawcost::Experiment> = std::sync::OnceLock::new();
    ON.get_or_init(|| {
        crate::drawcost::Experiment::parse(std::env::var("VICTORY_CLAMP_EPOCHS").ok().as_deref(), false)
    })
    .on()
}

/// Whether indirect draws and mesh dispatches of one record each are
/// clamped a window at a time (`VICTORY_CLAMP_WINDOW`: `1` on, `abK` with
/// the draw cost profile's A/B schedule, off by default): after
/// Marvisak/VIctory #3197 and fxceless/victory-fork's `VICTORY_CLAMP_WINDOW`.
///
/// Grand Theft Auto VI draws its meshes one record a call from slots of an
/// argument buffer its own passes wrote, so every call whose clamp cannot
/// go into the prelude had a compute dispatch of ours between two barriers
/// in front of it: on D3DMetal that ends the render pass, about 60-70 us a
/// draw against 1 us without (`drawcost_bench`), some 1,400 a world frame.
///
/// With the switch the first such call records ONE clamp pass
/// ([`windowed`]) where its own clamp would be, whose table of records the
/// CPU keeps filling while the list is recorded; the calls after it that
/// read the same argument buffer with the same kind and stride add their
/// record to the table and read it clamped from the window's slot, with no
/// pass, barrier or pipeline change of their own. A call joins only while
/// nothing the list recorded since the window opened may have written
/// buffers on the GPU (the list's write generation,
/// `crate::host::WriteHazard::generation`), so the pass, run where the
/// window opened, reads every record as its own clamp would have. The
/// pass charges the list's budget record by record in the calls' order,
/// as single clamps did one after the other.
pub(crate) fn clamp_window_enabled() -> bool {
    static ON: std::sync::OnceLock<crate::drawcost::Experiment> = std::sync::OnceLock::new();
    ON.get_or_init(|| {
        crate::drawcost::Experiment::parse(std::env::var("VICTORY_CLAMP_WINDOW").ok().as_deref(), false)
    })
    .on()
}

#[cfg(test)]
std::thread_local! {
    static TEST_GATHER: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// [`clamp_gather_enabled`] as `on` while `f` runs on this thread (the
/// prelude is recorded by the thread that calls `Host::execute`).
#[cfg(test)]
pub(crate) fn with_clamp_gather<R>(on: bool, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            TEST_GATHER.with(|c| c.set(self.0));
        }
    }
    let previous = TEST_GATHER.with(|c| c.replace(Some(on)));
    let _restore = Restore(previous);
    f()
}

fn clamp_gather_switch() -> crate::drawcost::Experiment {
    static ON: std::sync::OnceLock<crate::drawcost::Experiment> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let asked =
            crate::drawcost::Experiment::parse(std::env::var("VICTORY_CLAMP_GATHER").ok().as_deref(), false);
        if asked != crate::drawcost::Experiment::Off {
            tracing::info!(?asked, "VICTORY_CLAMP_GATHER: a host list's hoisted clamps run as gather passes");
        }
        asked
    })
}

/// Whether the clamps a host list hoisted into its prelude run as gather
/// passes, one dispatch for all of them, where the batch records one
/// dispatch and one barrier per call (`VICTORY_CLAMP_GATHER`: `1` on, `abK`
/// with the draw cost profile's A/B schedule, off by default). Grand Theft
/// Auto VI hoists about a thousand single-record clamps a world frame into
/// some two hundred lists' preludes (dispatch census, 2026-11-28).
///
/// A pass walks a table the CPU fills when the prelude is recorded
/// ([`plan_gather`]): each record's source (up to [`GATHER_SOURCES`] title
/// buffers' copies a pass), its byte offset there, where its clamped form
/// goes in the list's hoisted arguments, and its call's count word, in the
/// calls' order, so the list's budget is charged as the calls' own clamps
/// charged it one after the other. A call of more than [`GATHER_RECORDS`]
/// records keeps its own dispatch, between passes.
///
/// Every record in the table is one a call hoisted: nothing recorded in
/// the list before that call may have written it, or its count
/// (`crate::host::WriteHazard::can_hoist`, which is stricter than a
/// window's unchanged write generation). The prelude runs before the list,
/// so the pass reads what each call's own clamp read there and writes what
/// the calls' executions read later in the list.
pub(crate) fn clamp_gather_enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_GATHER.with(std::cell::Cell::get) {
        return on;
    }
    clamp_gather_switch().on()
}

/// Whether the switch asks for gather passes at all (from the start of the
/// run, whatever the A/B stage), so the pipeline is made before any lock
/// is taken.
fn clamp_gather_asked() -> bool {
    #[cfg(test)]
    if TEST_GATHER.with(std::cell::Cell::get) == Some(true) {
        return true;
    }
    clamp_gather_switch() != crate::drawcost::Experiment::Off
}

/// The most records a call takes in a gather pass ([`clamp_gather_enabled`]):
/// a row each.
pub(crate) const GATHER_RECORDS: u32 = 64;

/// The sources one gather pass reads (the shader's t0 and t2-t8).
pub(crate) const GATHER_SOURCES: usize = 8;

/// A row's count source when its call has no count buffer.
const UNCOUNTED: u32 = 15;

/// One step of a prelude's clamps in gather form ([`plan_gather`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum GatherStep {
    /// One pass over rows `first..first + rows` of the table: records of
    /// the buffers at `sources` (GPU addresses, the pass's sources in
    /// order), clamped into the buffer at `dest`.
    Pass { first: u32, rows: u32, dest: u64, sources: Vec<u64> },
    /// The call at this index of the prelude's clamps, clamped by a
    /// dispatch of its own as the batch does.
    Single(usize),
}

/// Where a hoisted call's records lie for a gather pass: the byte offset
/// of its first record in its source and of its clamped form in its
/// destination, and its count word's source and byte offset there. `None`:
/// the call keeps its own dispatch (too many records, or offsets past what
/// a row holds).
fn gather_shape(c: &PendingClamp) -> Option<(u32, u32, Option<(u64, u32)>)> {
    if c.records > GATHER_RECORDS
        || c.kind >= UNCOUNTED
        || !c.stride.is_multiple_of(4)
        || !c.src_base.is_multiple_of(4)
        || !c.dst_base.is_multiple_of(4)
    {
        return None;
    }
    // The last record's last word must lie within a row's reach: records
    // are at most 20 bytes, and strides cover them.
    let span = u64::from(c.stride) * u64::from(c.records.max(1)) + 20;
    let fits = |at: u64, base: u64| {
        let offset = at.checked_sub(base)?;
        (offset.is_multiple_of(4) && offset + span <= u64::from(u32::MAX)).then_some(offset as u32)
    };
    let src = fits(c.src_gpu, c.src_base)?;
    let dst = fits(c.dst_gpu, c.dst_base)?;
    let count = match c.count_gpu {
        Some(at) => {
            let base = c.count_base.unwrap_or(at);
            if !base.is_multiple_of(4) {
                return None;
            }
            let offset = u32::try_from(at.checked_sub(base)?)
                .ok()
                .filter(|o| o.is_multiple_of(4) && *o <= u32::MAX - 4)?;
            Some((base, offset))
        }
        None => None,
    };
    Some((src, dst, count))
}

/// A prelude's hoisted clamps (in the calls' order) as gather passes: the
/// table's rows (four words each, the layout in `indirect-clamp.hlsl`) and
/// the steps that record them. A pass ends only where the next call cannot
/// join it: a ninth source, another destination buffer, or a call that
/// keeps its own dispatch ([`gather_shape`]), which runs between passes,
/// so the calls are charged to the budget in their order.
pub(crate) fn plan_gather(clamps: &[PendingClamp]) -> (Vec<[u32; 4]>, Vec<GatherStep>) {
    struct Open {
        first: u32,
        dest: u64,
        sources: Vec<u64>,
    }
    fn close(open: &mut Option<Open>, rows: usize, steps: &mut Vec<GatherStep>) {
        if let Some(o) = open.take() {
            steps.push(GatherStep::Pass { first: o.first, rows: rows as u32 - o.first, dest: o.dest, sources: o.sources });
        }
    }
    fn slot(sources: &mut Vec<u64>, base: u64) -> u32 {
        match sources.iter().position(|&s| s == base) {
            Some(at) => at as u32,
            None => {
                sources.push(base);
                (sources.len() - 1) as u32
            }
        }
    }
    let mut rows: Vec<[u32; 4]> = Vec::new();
    let mut steps = Vec::new();
    let mut open: Option<Open> = None;
    for (i, c) in clamps.iter().enumerate() {
        if c.records == 0 {
            continue;
        }
        let Some((src, dst, count)) = gather_shape(c) else {
            close(&mut open, rows.len(), &mut steps);
            steps.push(GatherStep::Single(i));
            continue;
        };
        let new_sources = |sources: &[u64]| {
            let mut n = usize::from(!sources.contains(&c.src_base));
            if let Some((base, _)) = count
                && base != c.src_base
                && !sources.contains(&base)
            {
                n += 1;
            }
            n
        };
        let joins = open
            .as_ref()
            .is_some_and(|o| o.dest == c.dst_base && o.sources.len() + new_sources(&o.sources) <= GATHER_SOURCES);
        if !joins {
            close(&mut open, rows.len(), &mut steps);
            open = Some(Open { first: rows.len() as u32, dest: c.dst_base, sources: Vec::new() });
        }
        let Some(o) = open.as_mut() else { continue };
        let source = slot(&mut o.sources, c.src_base);
        let (counter, count_at) = match count {
            Some((base, at)) => (slot(&mut o.sources, base), at),
            None => (UNCOUNTED, 0),
        };
        for k in 0..c.records {
            rows.push([
                c.kind | source << 4 | counter << 8 | k << 12,
                src + k * c.stride,
                dst + k * c.stride,
                count_at,
            ]);
        }
    }
    close(&mut open, rows.len(), &mut steps);
    (rows, steps)
}

/// Counts a prelude's clamps for the draw cost profile, each against the
/// call before it in the same prelude: the first of the prelude, the same
/// source buffer, kind and stride (what a window would take), another
/// source buffer, another kind or stride, a call of more than one record or
/// with a count buffer; the source buffers the prelude reads, and the
/// clamp dispatches it records (`dispatches`), of them gather passes and
/// calls that kept their own in gather form (`steps`).
pub(crate) fn note_prelude(clamps: &[PendingClamp], dispatches: u64, steps: Option<&[GatherStep]>) {
    use crate::drawcost::{K, add, on};
    if !on() {
        return;
    }
    let mut last: Option<&PendingClamp> = None;
    let mut buffers: Vec<u64> = Vec::new();
    let mut calls = 0;
    for c in clamps.iter().filter(|c| c.records != 0) {
        calls += 1;
        if !buffers.contains(&c.src_base) {
            buffers.push(c.src_base);
        }
        let k = match last {
            None => K::PreFirst,
            Some(_) if c.records != 1 || c.count_gpu.is_some() => K::PreMulti,
            Some(l) if l.src_base != c.src_base => K::PreSource,
            Some(l) if (l.kind, l.stride) != (c.kind, c.stride) => K::PreKind,
            Some(_) => K::PreSame,
        };
        add(k, 1);
        last = Some(c);
    }
    if calls == 0 {
        return;
    }
    add(K::PreLists, 1);
    add(K::PreClamps, calls);
    add(K::PreBuffers, buffers.len() as u64);
    add(K::PreDispatches, dispatches);
    if let Some(steps) = steps {
        for step in steps {
            match step {
                GatherStep::Pass { rows, .. } => {
                    add(K::GatherPasses, 1);
                    add(K::GatherRows, u64::from(*rows));
                }
                GatherStep::Single(_) => add(K::GatherAlone, 1),
            }
        }
    }
}

/// Records one window clamps at most (a multiple of the clamp's 64 lanes).
pub(crate) const WINDOW_SLOTS: u32 = 256;

/// The widest record a window takes (an indexed draw's 20 bytes, a mesh
/// dispatch's 12, or more for the title's padded records).
const WINDOW_STRIDE: u32 = 64;

/// A host list's open window of clamps ([`windowed`]).
pub(crate) struct Window {
    /// The arguments' host copy, by its GPU address, and the records' kind
    /// and stride: one of each a window.
    base: u64,
    kind: u32,
    stride: u32,
    /// The table: upload memory of the list, word 0 the records, then their
    /// byte offsets from `base`.
    table: usize,
    records: u32,
    /// The list's argument buffer, the clamped records in slots `stride`
    /// apart, readable as arguments while the window is open.
    out: ID3D12Resource,
    /// The list's write generation when the window opened.
    generation: u64,
}

// SAFETY: D3D12 objects are free-threaded; the table is the list's own
// upload memory, written by the list's one recording thread.
unsafe impl Send for Window {}

/// Ends `list`'s open window, if any: its argument buffer back to common.
/// Before anything else uses that buffer (a single clamp), and before the
/// list closes.
pub(crate) fn end_window(list: &HostList) {
    let Some(window) = list.window.lock().unwrap_or_else(|e| e.into_inner()).take() else {
        return;
    };
    done(list, &window.out);
}

/// The clamped record of an indirect call of one record of `kind` and
/// `stride` at byte `offset` of the host copy at GPU address `base` (no
/// count buffer, a draw or mesh dispatch), in `list`'s open window or in
/// one opened for it ([`clamp_window_enabled`]): the window's argument
/// buffer, the record's byte offset in it, and whether a pass was recorded
/// (which replaced the list's compute root signature and pipeline). `None`:
/// the caller clamps the call on its own.
pub(crate) fn windowed(
    list: &HostList,
    (base, offset): (u64, u64),
    (kind, stride): (u32, u32),
) -> Option<(ID3D12Resource, u64, bool)> {
    const DISPATCH: u32 = 2;
    if kind == DISPATCH || !(12..=WINDOW_STRIDE).contains(&stride) || !stride.is_multiple_of(4) {
        return None;
    }
    let offset = u32::try_from(offset).ok().filter(|o| o.is_multiple_of(4) && o.checked_add(stride).is_some())?;
    if !base.is_multiple_of(4) {
        return None;
    }
    let generation = list.write_generation();
    // Why the call cannot join the open window, if it cannot (the draw cost
    // profile's counter).
    let missed = match list.window.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
        None => Some(crate::drawcost::K::WinOpenFresh),
        Some(w) if w.base != base || w.kind != kind || w.stride != stride => Some(crate::drawcost::K::WinOpenKey),
        Some(w) if w.generation != generation => Some(crate::drawcost::K::WinOpenGeneration),
        Some(w) if w.records >= WINDOW_SLOTS => Some(crate::drawcost::K::WinOpenFull),
        Some(_) => None,
    };
    let opened = missed.is_some();
    if let Some(k) = missed {
        crate::drawcost::add(k, 1);
    }
    if opened {
        end_window(list);
        let c = clamp()?;
        let budget = list.budget()?;
        let (table_gpu, table) = list.scratch(4 + 4 * u64::from(WINDOW_SLOTS))?;
        let out = list.arguments(u64::from(WINDOW_SLOTS) * u64::from(stride))?;
        // SAFETY: the first word of the list's upload memory, until it is
        // reset; the GPU reads it when the list runs.
        unsafe { (table as *mut u32).write_volatile(0) };
        let constants = [kind, stride, WINDOW_SLOTS, 2, widest(), rest()];
        let l = &list.list;
        // SAFETY: an open list; our root signature, pipeline and buffers,
        // the title buffer's copy the caller's list holds.
        unsafe {
            // Earlier shader writes (the title's argument passes) first.
            l.ResourceBarrier(&[
                uav_barrier(),
                transition(&out, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
            ]);
            l.SetComputeRootSignature(&c.root);
            l.SetPipelineState(&c.pso);
            l.SetComputeRoot32BitConstants(0, constants.len() as u32, constants.as_ptr().cast(), 0);
            l.SetComputeRootShaderResourceView(1, base);
            l.SetComputeRootUnorderedAccessView(2, budget);
            l.SetComputeRootUnorderedAccessView(3, out.GetGPUVirtualAddress());
            l.SetComputeRootShaderResourceView(4, table_gpu);
            if c.words {
                l.SetComputeRootUnorderedAccessView(5, budget);
            }
            l.Dispatch(1, 1, 1);
            l.ResourceBarrier(&[
                uav_barrier(),
                transition(&out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT),
            ]);
        }
        CLAMPS[1].fetch_add(1, Ordering::Relaxed);
        crate::drawcost::add(crate::drawcost::K::WindowOpened, 1);
        *list.window.lock().unwrap_or_else(|e| e.into_inner()) = Some(Window {
            base,
            kind,
            stride,
            table: table as usize,
            records: 0,
            out,
            generation,
        });
    }
    let mut slot = list.window.lock().unwrap_or_else(|e| e.into_inner());
    let w = slot.as_mut()?;
    let at = w.records;
    // SAFETY: the table's words lie in the list's upload memory, alive until
    // it is reset; the GPU reads them only when the list runs. The count is
    // written after the offset.
    unsafe {
        let t = w.table as *mut u32;
        t.add(1 + at as usize).write_volatile(offset);
        w.records += 1;
        t.write_volatile(w.records);
    }
    RECORDS[0].fetch_add(1, Ordering::Relaxed);
    crate::drawcost::add(crate::drawcost::K::WindowRecords, 1);
    Some((w.out.clone(), u64::from(at) * u64::from(stride), opened))
}

/// A measurement probe, not a fix (`VICTORY_CLAMP_EARLY`: `1`, or `abK`
/// with the draw cost profile's A/B schedule; off by default): the clamp of
/// every indirect mesh dispatch goes into its host list's prelude, even
/// where an earlier command of the list may write its record. Such a
/// dispatch then runs with the record as it was when the list started (the
/// last frame's, where the title's pass rewrites it each frame), clamped,
/// so it cannot run away; what it draws may be a frame old. Mesh records
/// only: they hold group counts alone, which the clamp bounds, where draw
/// records also hold offsets it passes on. It measures what inline clamps
/// cost a frame, against the same scenes.
pub(crate) fn early_mesh_clamps() -> bool {
    static ON: std::sync::OnceLock<crate::drawcost::Experiment> = std::sync::OnceLock::new();
    ON.get_or_init(|| {
        crate::drawcost::Experiment::parse(std::env::var("VICTORY_CLAMP_EARLY").ok().as_deref(), false)
    })
    .on()
}

/// Whether the argument clamp compute pipeline is available on this host.
pub(crate) fn available() -> bool {
    clamp().is_some()
}

/// One indirect execution's clamp hoisted into a host list's prelude.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PendingClamp {
    pub(crate) src_gpu: u64,
    pub(crate) dst_gpu: u64,
    pub(crate) count_gpu: Option<u64>,
    pub(crate) kind: u32,
    pub(crate) stride: u32,
    pub(crate) records: u32,
    /// The GPU addresses of the buffers `src_gpu`, `dst_gpu` and
    /// `count_gpu` lie in (the start of each resource), for gather passes
    /// ([`plan_gather`]): a pass reads a source only through a view of its
    /// own buffer.
    pub(crate) src_base: u64,
    pub(crate) dst_base: u64,
    pub(crate) count_base: Option<u64>,
}

const SOURCE: &str = include_str!("indirect-clamp.hlsl");

/// The most groups in x the clamp lets a dispatch run (2^20 groups in all
/// still bound it). The title's tile passes are dispatches of one group per
/// 8x4 tile of the picture, 67,440 and 47,760 for its two tile classes in a
/// frame at 2560x1440 (measured on Windows in VIctory-7900XTX, 84eae35);
/// cut to 65,535, the last tiles, the lowest of the picture, never run.
/// The console runs what it is asked, and so does D3DMetal: an M5 Pro ran
/// every group of indirect dispatches up to 2^20 wide. D3D12's own limit,
/// 65,535, stays for other hosts. `VICTORY_INDIRECT_WIDE=0` or `1`
/// overrides.
pub(crate) fn widest() -> u32 {
    static WIDEST: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *WIDEST.get_or_init(|| {
        let wide = match std::env::var("VICTORY_INDIRECT_WIDE").as_deref() {
            Ok("0") => false,
            Ok("1") => true,
            _ => crate::shader_cache::under_wine(),
        };
        if wide { 1 << 20 } else { 65_535 }
    })
}

#[cfg(test)]
std::thread_local! {
    static TEST_REST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// [`rest`] as `on` while `f` runs on this thread.
#[cfg(test)]
pub(crate) fn with_rest<R>(on: bool, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            TEST_REST.with(|c| c.set(self.0));
        }
    }
    let previous = TEST_REST.with(|c| c.replace(Some(on)));
    let _restore = Restore(previous);
    f()
}

/// Whether a record that does not fit in what is left of its list's budget
/// takes the rest, so that every record after it runs empty too (as before;
/// `VICTORY_INDIRECT_REST=0`: it takes nothing, and the records after it
/// that fit run). One record whose cost is garbage then empties its list's
/// budget and loses every later draw of the list, and which record that is
/// may change from frame to frame: suspected of the flicker and the missing
/// draws outdoors (foxhound 49f9aa03, after Belobug 76387c2d; foxhound later
/// made 0 its default). The frame line says how many records a frame ran
/// empty for want of budget ([`take_refused`]).
pub(crate) fn rest() -> u32 {
    #[cfg(test)]
    if let Some(on) = TEST_REST.with(std::cell::Cell::get) {
        return u32::from(on);
    }
    static REST: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *REST.get_or_init(|| u32::from(std::env::var_os("VICTORY_INDIRECT_REST").is_none_or(|v| v != "0")))
}

/// The records that ran empty for want of their list's budget, and the
/// largest cost of one, as clamps noted them in a list's budget words
/// (`HostList::budget`, read once the list has run).
static REFUSED: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Counts what a list's run noted: `refused` records, the largest `cost`.
pub(crate) fn note_refused(refused: u32, cost: u32) {
    if refused != 0 {
        REFUSED[0].fetch_add(u64::from(refused), Ordering::Relaxed);
        REFUSED[1].fetch_max(u64::from(cost), Ordering::Relaxed);
    }
}

/// Records run empty for want of budget since the last call, and the
/// largest cost of one.
pub(crate) fn take_refused() -> [u64; 2] {
    REFUSED.each_ref().map(|n| n.swap(0, Ordering::Relaxed))
}

struct Clamp {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    /// Built from [`WORDS_SOURCE`], which also reads the budget as words
    /// through root view 5 (the other views are those of [`SOURCE`]).
    words: bool,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Clamp {}
// SAFETY: as above.
unsafe impl Sync for Clamp {}

fn clamp() -> Option<&'static Clamp> {
    static CLAMP: std::sync::OnceLock<Option<Clamp>> = std::sync::OnceLock::new();
    CLAMP
        .get_or_init(|| match make() {
            Ok(c) => Some(c),
            Err(e) => {
                tracing::warn!(error = %e, "no argument clamp: indirect execution dropped");
                None
            }
        })
        .as_ref()
}

fn make() -> windows::core::Result<Clamp> {
    #[cfg(victory_dxc_clamp)]
    match precompiled() {
        Ok(clamp) => {
            tracing::info!("argument clamp: using precompiled 64-thread shader");
            return Ok(clamp);
        }
        Err(e) => tracing::warn!(error = %e, "precompiled argument clamp unavailable"),
    }
    make_fxc().or_else(|e| {
        tracing::info!(error = %e, "argument clamp: building the one-thread form");
        make_words()
    })
}

/// The clamp compiled by DXC at build time. D3DMetal finds a shader by the
/// `HASH` part of its container, and DXC leaves that and the container
/// digest as zeros when it cannot find `dxil.dll` to sign with, which would
/// make this shader share a cache entry with every other unsigned one (issue
/// #4). So both are checked here and set when they are zero.
#[cfg(victory_dxc_clamp)]
fn precompiled() -> windows::core::Result<Clamp> {
    let mut bytes = include_bytes!(concat!(env!("OUT_DIR"), "/indirect-clamp.dxil")).to_vec();
    match victory_shader::emit::sign_container(&mut bytes) {
        Ok(true) => tracing::info!("argument clamp: the compiled shader was unsigned, its digests are set"),
        Ok(false) => {}
        Err(e) => tracing::warn!(error = %e, "argument clamp: could not check the compiled shader's digests"),
    }
    from_bytes(&bytes)
}

/// The clamp for Wine's HLSL compiler (vkd3d-shader), which has no `Load`
/// on `RWByteAddressBuffer`, no stores to indexed group-shared memory and
/// no `[RootSignature]`: [`SOURCE`]'s clamp, read through structured views
/// of the same buffers, and one thread charging the records in order
/// instead of a group of 64. The results are the same.
const WORDS_SOURCE: &str = r#"
cbuffer Record : register(b0) { uint kind; uint stride; uint records; uint counted; uint widest; uint rest; };
StructuredBuffer<uint> argWords : register(t0);
RWByteAddressBuffer budget : register(u1);
RWByteAddressBuffer dest : register(u0);
StructuredBuffer<uint> countWords : register(t1);
RWStructuredBuffer<uint> budgetWords : register(u2);
static const uint BUDGET = 1u << 27;
static const uint GROUPS = 1u << 20;
uint3 load3(uint at) { return uint3(argWords[at / 4], argWords[at / 4 + 1], argWords[at / 4 + 2]); }
uint clamped(uint at, uint to) {
    uint cost;
    if (kind <= 1) {
        uint count = min(argWords[at / 4], 1u << 24);
        uint instances = min(argWords[at / 4 + 1], (1u << 26) / max(count, 1u));
        cost = count * instances;
        dest.Store2(to, uint2(count, instances));
        if (kind == 1) {
            dest.Store3(to + 8, uint3(argWords[at / 4 + 2], argWords[at / 4 + 3], argWords[at / 4 + 4]));
        } else {
            dest.Store2(to + 8, uint2(argWords[at / 4 + 2], argWords[at / 4 + 3]));
        }
    } else if (kind == 2) {
        uint3 g = load3(at);
        g = uint3(g.x <= widest ? g.x : 65535u, min(g.y, 65535u), min(g.z, 65535u));
        if ((g.y != 0 && g.x > GROUPS / g.y) || (g.z != 0 && g.x * g.y > GROUPS / g.z)) {
            g = uint3(0, 0, 0);
        }
        cost = g.x * g.y * g.z * 64;
        dest.Store3(to, g);
    } else {
        uint3 g = load3(at);
        g = uint3(min(g.x, 65535u), min(g.y, 1u), min(g.z, 1u));
        cost = g.x * g.y * g.z * 128;
        dest.Store3(to, g);
    }
    return cost;
}
[numthreads(1, 1, 1)]
void main() {
    uint left = BUDGET - min(budgetWords[0], BUDGET);
    uint refused = 0;
    uint largest = 0;
    uint walked = records;
    if ((counted & 3u) != 0) {
        walked = min(records, countWords[0]);
    }
    bool window = (counted & 2u) != 0;
    for (uint record = 0; record < walked; record++) {
        uint to = record * stride;
        uint at = window ? countWords[1 + record] : to;
        uint cost = clamped(at, to);
        if (cost > left) {
            // A record that does not fit runs empty. With `rest` it takes
            // what is left, so those after it run empty too.
            dest.Store(to, 0);
            refused += 1;
            largest = max(largest, cost);
            if (rest != 0) {
                left = 0;
            }
        } else {
            left -= cost;
        }
    }
    budget.Store(0, BUDGET - left);
    if (refused != 0) {
        budget.Store(4, budgetWords[1] + refused);
        budget.Store(8, max(budgetWords[2], largest));
    }
}
"#;

fn make_words() -> windows::core::Result<Clamp> {
    use crate::compute::Param;
    let params = [
        Param::Constants { register: 0, count: 6 },
        Param::Srv { register: 0, space: 0 },
        Param::Uav { register: 1 },
        Param::Uav { register: 0 },
        Param::Srv { register: 1, space: 0 },
        Param::Uav { register: 2 },
    ];
    let (root, pso) = crate::compute::pipeline(WORDS_SOURCE, s!("clamp"), 0, &params)?;
    Ok(Clamp { root, pso, words: true })
}

fn make_fxc() -> windows::core::Result<Clamp> {
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: the source and names live through the call; out pointers ours.
    let compiled = unsafe {
        D3DCompile(
            SOURCE.as_ptr().cast(),
            SOURCE.len(),
            s!("clamp"),
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(e) = compiled {
        if let Some(errors) = errors {
            // SAFETY: the blob's own bytes.
            let text = unsafe {
                std::slice::from_raw_parts(errors.GetBufferPointer().cast::<u8>(), errors.GetBufferSize())
            };
            tracing::warn!("argument clamp: {}", String::from_utf8_lossy(text));
        }
        return Err(e);
    }
    let code = code.ok_or_else(windows::core::Error::empty)?;
    // SAFETY: the compiler owns the blob until this call returns.
    let bytes = unsafe { std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize()) };
    from_bytes(bytes)
}

/// The gather form of the clamp ([`clamp_gather_enabled`]), made once; the
/// classic one-thread form has none, so without it hoisted clamps keep the
/// batch.
fn gather_pipeline() -> Option<&'static Clamp> {
    static GATHER: std::sync::OnceLock<Option<Clamp>> = std::sync::OnceLock::new();
    GATHER
        .get_or_init(|| match make_gather() {
            Ok(g) => Some(g),
            Err(e) => {
                tracing::warn!(error = %e, "no gather form of the argument clamp: hoisted clamps stay one dispatch each");
                None
            }
        })
        .as_ref()
}

/// Whether gather passes can be recorded on this host.
pub(crate) fn gather_available() -> bool {
    gather_pipeline().is_some()
}

fn make_gather() -> windows::core::Result<Clamp> {
    #[cfg(victory_dxc_clamp)]
    {
        let mut bytes = include_bytes!(concat!(env!("OUT_DIR"), "/indirect-gather.dxil")).to_vec();
        match victory_shader::emit::sign_container(&mut bytes) {
            Ok(true) => tracing::info!("argument clamp: the compiled gather form was unsigned, its digests are set"),
            Ok(false) => {}
            Err(e) => tracing::warn!(error = %e, "argument clamp: could not check the compiled gather form's digests"),
        }
        match from_bytes(&bytes) {
            Ok(g) => {
                tracing::info!("argument clamp: using the precompiled gather form");
                return Ok(g);
            }
            Err(e) => tracing::warn!(error = %e, "precompiled gather form unavailable"),
        }
    }
    let mut code: Option<ID3DBlob> = None;
    // SAFETY: the source and names live through the call; out pointers ours.
    unsafe {
        D3DCompile(
            SOURCE.as_ptr().cast(),
            SOURCE.len(),
            s!("clamp"),
            None,
            None,
            s!("gather"),
            s!("cs_5_1"),
            0,
            0,
            &mut code,
            None,
        )?
    };
    let code = code.ok_or_else(windows::core::Error::empty)?;
    // SAFETY: the compiler owns the blob until this call returns.
    let bytes = unsafe { std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize()) };
    from_bytes(bytes)
}

fn from_bytes(bytes: &[u8]) -> windows::core::Result<Clamp> {
    let device = &host().ok_or_else(windows::core::Error::empty)?.device;
    // SAFETY: D3D12 validates the bytecode and its embedded root signature.
    unsafe {
        let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes)?;
        let pso = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: bytes.as_ptr().cast(),
                BytecodeLength: bytes.len(),
            },
            ..Default::default()
        })?;
        Ok(Clamp { root, pso, words: false })
    }
}

/// Records, in `list`, the clamp of `records` records of `kind` (PC
/// argument numbering) `stride` bytes apart at host address `gpu` (a title
/// buffer's copy, only read) into the list's own argument buffer, left
/// ready to be read as arguments: that buffer, for [`done`] after the
/// execution. Replaces the list's compute root signature and pipeline
/// (callers bind theirs after). `None` if the clamp is not available.
///
/// `count` is the host address of the title's record count (a title
/// buffer's copy, only read): the clamp then stops at the lesser of it and
/// `records`, which is where ExecuteIndirect stops. A count that is not
/// 4-byte aligned is not read: every record is clamped.
///
/// Title buffers' copies are never transitioned: they are common between
/// submissions and every use promotes them (shader and root views, the
/// input assembler, these reads), with unordered-access barriers for order.
/// Only the list's argument buffer moves, common, unordered access,
/// indirect argument, common: its states are known whatever order lists
/// run in.
// shortcut: a buffer a shader writes through an unordered view and the
// input assembler then reads in one submission is, by the letter of D3D12,
// promoted to a write state the input assembler may not use (the debug
// layer cannot see view accesses; GPU-based validation might); upgrade to
// per-list tracked buffer states if a driver or that validation minds.
pub(crate) fn bound(
    list: &HostList,
    gpu: u64,
    (kind, stride, records): (u32, u32, u32),
    count: Option<u64>,
) -> Option<ID3D12Resource> {
    bound_with(clamp()?, list, gpu, (kind, stride, records), count)
}

/// [`bound`] with a given clamp.
fn bound_with(
    c: &Clamp,
    list: &HostList,
    gpu: u64,
    (kind, stride, records): (u32, u32, u32),
    count: Option<u64>,
) -> Option<ID3D12Resource> {
    let budget = list.budget()?;
    if !gpu.is_multiple_of(4) || !stride.is_multiple_of(4) {
        return None;
    }
    // A window uses the same argument buffer.
    end_window(list);
    let count = count.filter(|at| at.is_multiple_of(4));
    RECORDS[0].fetch_add(u64::from(records), Ordering::Relaxed);
    if count.is_some() {
        RECORDS[1].fetch_add(u64::from(records), Ordering::Relaxed);
    }
    CLAMPS[1].fetch_add(1, Ordering::Relaxed);
    let out = list.arguments(u64::from(stride) * u64::from(records.max(1)))?;
    let l = &list.list;
    let constants = [kind, stride, records, u32::from(count.is_some()), widest(), rest()];
    // SAFETY: an open list; our root signature, pipeline and buffers, and
    // title buffers' copies the caller's list holds.
    unsafe {
        // Earlier shader writes (the title's argument passes) first.
        l.ResourceBarrier(&[
            uav_barrier(),
            transition(&out, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        ]);
        l.SetComputeRootSignature(&c.root);
        l.SetPipelineState(&c.pso);
        l.SetComputeRoot32BitConstants(0, constants.len() as u32, constants.as_ptr().cast(), 0);
        l.SetComputeRootShaderResourceView(1, gpu);
        l.SetComputeRootUnorderedAccessView(2, budget);
        l.SetComputeRootUnorderedAccessView(3, out.GetGPUVirtualAddress());
        // Set even when not read: a root view has to be set.
        l.SetComputeRootShaderResourceView(4, count.unwrap_or(gpu));
        if c.words {
            l.SetComputeRootUnorderedAccessView(5, budget);
        }
        // One group walks every record (up to the count).
        l.Dispatch(records.min(1), 1, 1);
        l.ResourceBarrier(&[
            uav_barrier(),
            transition(&out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT),
        ]);
    }
    Some(out)
}

/// Queues an indirect argument clamp to run in `list`'s prelude before
/// `list.list` starts, allocating a disjoint slice from `list`'s hoisted
/// argument arena. Returns the arena buffer and byte offset ready for
/// `ExecuteIndirect` (the prelude transitions the buffer into
/// `INDIRECT_ARGUMENT`, and `list.close()` transitions it back to `COMMON`).
#[cfg(test)]
pub(crate) fn enqueue(
    list: &HostList,
    gpu: u64,
    spec: (u32, u32, u32),
    count: Option<u64>,
) -> Option<(ID3D12Resource, u64)> {
    enqueue_in(list, (gpu, 0), spec, count.map(|at| (at, 0)))
}

/// [`enqueue`] for records at byte `offset` of the buffer at GPU address
/// `base`, and a count word likewise: a gather pass reads each source
/// through a view of its own buffer ([`plan_gather`]).
pub(crate) fn enqueue_in(
    list: &HostList,
    (base, offset): (u64, u64),
    (kind, stride, records): (u32, u32, u32),
    count: Option<(u64, u64)>,
) -> Option<(ID3D12Resource, u64)> {
    let _ = clamp()?;
    if clamp_gather_asked() {
        // Made here, where no lock is held, not when a prelude is recorded.
        let _ = gather_pipeline();
    }
    let gpu = base + offset;
    if !gpu.is_multiple_of(4) || !stride.is_multiple_of(4) {
        return None;
    }
    let count = count.filter(|&(b, o)| (b + o).is_multiple_of(4));
    let count_gpu = count.map(|(b, o)| b + o);
    let bytes = u64::from(stride) * u64::from(records.max(1));
    let out = list.enqueue_hoisted_clamp(bytes, |dst_gpu, dst_base| PendingClamp {
        src_gpu: gpu,
        dst_gpu,
        count_gpu,
        kind,
        stride,
        records,
        src_base: base,
        dst_base,
        count_base: count.map(|(b, _)| b),
    })?;
    RECORDS[0].fetch_add(u64::from(records), Ordering::Relaxed);
    if count_gpu.is_some() {
        RECORDS[1].fetch_add(u64::from(records), Ordering::Relaxed);
    }
    CLAMPS[0].fetch_add(1, Ordering::Relaxed);
    Some(out)
}

/// Records all hoisted argument clamps for a host list into its prelude
/// command list as one compute batch: one pre-batch barrier, one root
/// signature + PSO + budget bind, one dispatch per non-empty clamp (with a
/// UAV barrier between consecutive dispatches so the shared list budget is
/// charged in exact recorded order), and one post-batch transition into
/// `INDIRECT_ARGUMENT`.
///
/// With `gather` (the steps [`plan_gather`] made of `clamps`, and the GPU
/// address of its table's first row) a pass is one dispatch of the gather
/// form for many calls, and the calls that keep their own dispatch are
/// recorded between passes as above. The dispatches recorded.
pub(crate) fn record_batch(
    cmd: &ID3D12GraphicsCommandList,
    budget: u64,
    buffers: &[ID3D12Resource],
    clamps: &[PendingClamp],
    gather: Option<(&[GatherStep], u64)>,
) -> u64 {
    let Some(c) = clamp() else {
        return 0;
    };
    if buffers.is_empty() || clamps.is_empty() {
        return 0;
    }
    let mut pre = Vec::with_capacity(buffers.len() + 1);
    pre.push(uav_barrier());
    for buf in buffers {
        pre.push(transition(
            buf,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ));
    }
    let mut post = Vec::with_capacity(buffers.len() + 1);
    post.push(uav_barrier());
    for buf in buffers {
        post.push(transition(
            buf,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        ));
    }
    let (widest, rest) = (widest(), rest());
    let gather = gather.and_then(|(steps, table)| Some((gather_pipeline()?, steps, table)));
    let mut dispatched = 0u64;
    // SAFETY: `cmd` is the host list's open prelude command list; our clamp
    // pipelines, budget buffer, hoisted argument buffers, gather table and
    // title shadow copies are kept alive by the host list until reset.
    unsafe {
        cmd.ResourceBarrier(&pre);
        // Binds the classic clamp's root signature, pipeline and budget.
        let classic = || {
            cmd.SetComputeRootSignature(&c.root);
            cmd.SetPipelineState(&c.pso);
            cmd.SetComputeRootUnorderedAccessView(2, budget);
            if c.words {
                cmd.SetComputeRootUnorderedAccessView(5, budget);
            }
        };
        // One call's clamp, its own dispatch.
        let single = |clamp: &PendingClamp| {
            let constants = [
                clamp.kind,
                clamp.stride,
                clamp.records,
                u32::from(clamp.count_gpu.is_some()),
                widest,
                rest,
            ];
            cmd.SetComputeRoot32BitConstants(
                0,
                constants.len() as u32,
                constants.as_ptr().cast(),
                0,
            );
            cmd.SetComputeRootShaderResourceView(1, clamp.src_gpu);
            cmd.SetComputeRootUnorderedAccessView(3, clamp.dst_gpu);
            cmd.SetComputeRootShaderResourceView(4, clamp.count_gpu.unwrap_or(clamp.src_gpu));
            cmd.Dispatch(1, 1, 1);
        };
        match gather {
            None => {
                classic();
                for clamp in clamps {
                    if clamp.records == 0 {
                        continue;
                    }
                    if dispatched != 0 {
                        // Serialize budget read-modify-write between consecutive
                        // clamps in recorded order while staying in one compute pass.
                        cmd.ResourceBarrier(&[uav_barrier()]);
                    }
                    single(clamp);
                    dispatched += 1;
                }
            }
            Some((g, steps, table)) => {
                // Which pipeline is bound: the gather form's or the classic one.
                let mut gathering = None;
                for step in steps {
                    if dispatched != 0 {
                        // The budget, charged in the calls' order across passes.
                        cmd.ResourceBarrier(&[uav_barrier()]);
                    }
                    match step {
                        GatherStep::Pass { first, rows, dest, sources } => {
                            if gathering != Some(true) {
                                cmd.SetComputeRootSignature(&g.root);
                                cmd.SetPipelineState(&g.pso);
                                cmd.SetComputeRootUnorderedAccessView(2, budget);
                                gathering = Some(true);
                            }
                            let constants = [0, 0, *rows, 0, widest, rest];
                            cmd.SetComputeRoot32BitConstants(
                                0,
                                constants.len() as u32,
                                constants.as_ptr().cast(),
                                0,
                            );
                            let first_source = sources.first().copied().unwrap_or(table);
                            cmd.SetComputeRootShaderResourceView(1, first_source);
                            cmd.SetComputeRootUnorderedAccessView(3, *dest);
                            cmd.SetComputeRootShaderResourceView(4, table + 16 * u64::from(*first));
                            // Every source view is set, the unused ones to the first.
                            for s in 1..GATHER_SOURCES {
                                let at = sources.get(s).copied().unwrap_or(first_source);
                                cmd.SetComputeRootShaderResourceView(4 + s as u32, at);
                            }
                            cmd.Dispatch(1, 1, 1);
                        }
                        GatherStep::Single(i) => {
                            if gathering != Some(false) {
                                classic();
                                gathering = Some(false);
                            }
                            single(&clamps[*i]);
                        }
                    }
                    dispatched += 1;
                }
            }
        }
        cmd.ResourceBarrier(&post);
    }
    dispatched
}

/// Records the clamps were asked to walk (the maximum of each execution)
/// since the last call, and the part of them under a count buffer, where
/// the walk stops at the count.
pub(crate) fn take_records() -> [u64; 2] {
    RECORDS.each_ref().map(|n| n.swap(0, Ordering::Relaxed))
}
static RECORDS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Clamp invocations since the last call: `[hoisted, inline]`.
pub(crate) fn take_clamps() -> [u64; 2] {
    CLAMPS.each_ref().map(|n| n.swap(0, Ordering::Relaxed))
}
static CLAMPS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// After the execution: the list's argument buffer back to common.
pub(crate) fn done(list: &HostList, arguments: &ID3D12Resource) {
    // SAFETY: an open list and a live buffer.
    unsafe {
        list.list.ResourceBarrier(&[transition(
            arguments,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            D3D12_RESOURCE_STATE_COMMON,
        )])
    };
}

#[cfg(test)]
mod tests {
    /// The host GPU for the tests that clamp on it. A run of the suite
    /// under Wine has one (D3DMetal), so there a missing host fails the
    /// test instead of letting it pass without running: `None` only off
    /// Wine. With the build-time DXC shaders the gather form must be there
    /// too, so the gather arms of these tests run it.
    fn wine_host() -> Option<&'static crate::host::Host> {
        let host = super::host();
        assert!(host.is_some() || !crate::shader_cache::under_wine(), "no host GPU under Wine");
        #[cfg(victory_dxc_clamp)]
        if host.is_some() {
            assert!(super::gather_available(), "the precompiled gather form builds on the host");
        }
        host
    }

    /// The clamp compiles with the system's compiler and the host takes it.
    #[test]
    fn argument_clamp_builds() {
        if super::host().is_none() {
            return; // no host GPU here
        }
        assert!(super::clamp().is_some());
    }

    /// Every word the clamp `c` writes for `records` records of `kind` made
    /// from `seed` by a small generator, in one list with no count buffer.
    /// `None` without a host GPU.
    #[cfg(victory_dxc_clamp)]
    fn clamp_all(c: &super::Clamp, kind: u32, seed: u32, records: u32) -> Option<Vec<u32>> {
        let host = super::host()?;
        let per = match kind {
            0 => 4,
            1 => 5,
            _ => 3,
        };
        let all = per * records as usize;
        let (buffer, data) = host.shared_buffer(all as u64 * 4 + 16).unwrap();
        let data = data.cast::<u32>();
        let list = host.new_list().unwrap();
        let mut state = seed;
        // SAFETY: our mapped buffer, written before the list runs and read
        // after it has; a live buffer.
        unsafe {
            for at in 0..all {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                // Mostly small values, now and then a wild one.
                let word = if state >> 28 == 0 { state } else { (state >> 8) % 9000 };
                data.add(at).write_volatile(word);
            }
            let spec = (kind, per as u32 * 4, records);
            let out = super::bound_with(c, &list, buffer.GetGPUVirtualAddress(), spec, None).unwrap();
            super::done(&list, &out);
            list.close();
            host.execute(&[&list]);
            let mut out_data = std::ptr::null_mut();
            out.Map(0, None, Some(&mut out_data)).unwrap();
            Some((0..all).map(|i| out_data.cast::<u32>().add(i).read_volatile()).collect())
        }
    }

    /// The precompiled clamp is the one in use when it builds, and it writes
    /// what the clamp compiled at run time writes for the same records of
    /// every kind.
    #[cfg(victory_dxc_clamp)]
    #[test]
    #[ignore = "requires a hardware D3D12 queue and the build-time DXC shader"]
    fn hardware_uses_precompiled_clamp() {
        if super::host().is_none() {
            return; // no host GPU here
        }
        let precompiled = super::precompiled().expect("create pipeline from the compiled clamp");
        assert!(!precompiled.words);
        assert!(!super::clamp().expect("argument clamp").words);
        let reference = super::make_fxc().or_else(|_| super::make_words()).expect("the existing clamp");
        for (kind, seed, records) in [(0, 1, 200), (1, 2, 200), (2, 3, 130), (10, 4, 70), (0, 5, 3)] {
            let new = clamp_all(&precompiled, kind, seed, records).unwrap();
            let old = clamp_all(&reference, kind, seed, records).unwrap();
            assert_eq!(new, old, "kind {kind}, {records} records");
        }
    }

    /// Clamps `records` records of `kind`, filled by repeating `words`,
    /// `calls` times in one list: each record's first word in the list's
    /// argument buffer after (zero when it runs empty). The title's copy,
    /// one record more included, stays as written. `None` without a host
    /// GPU.
    fn clamped(kind: u32, words: &[u32], records: u32, calls: u32) -> Option<Vec<u32>> {
        clamped_under(kind, words, records, calls, None)
    }

    /// As [`clamped`], with the title's record count `count` (a word in a
    /// buffer of its own) if there is one.
    fn clamped_under(
        kind: u32,
        words: &[u32],
        records: u32,
        calls: u32,
        count: Option<u32>,
    ) -> Option<Vec<u32>> {
        let host = super::host()?;
        // Words in a record of `kind`.
        let per = match kind {
            0 => 4,
            1 => 5,
            _ => 3,
        };
        let spec = (kind, per as u32 * 4, records);
        let all = per * (records as usize + 1);
        let (buffer, data) = host.shared_buffer(all as u64 * 4).unwrap();
        let data = data.cast::<u32>();
        let list = host.new_list().unwrap();
        // SAFETY: our mapped buffer, written before the list runs and read
        // after it has; a live buffer.
        unsafe {
            for at in 0..all {
                data.add(at).write_volatile(words[at % words.len()]);
            }
            let gpu = buffer.GetGPUVirtualAddress();
            let (counter, word) = host.shared_buffer(4).unwrap();
            word.cast::<u32>().write_volatile(count.unwrap_or(0));
            let counted = count.map(|_| counter.GetGPUVirtualAddress());
            let mut out = None;
            for _ in 0..calls {
                let clamped = super::bound(&list, gpu, spec, counted).unwrap();
                super::done(&list, &clamped);
                out = Some(clamped);
            }
            list.close();
            host.execute(&[&list]);
            for at in 0..all {
                assert_eq!(data.add(at).read_volatile(), words[at % words.len()], "the title's copy as written");
            }
            let mut out_data = std::ptr::null_mut();
            out?.Map(0, None, Some(&mut out_data)).unwrap();
            let first = |i: usize| out_data.cast::<u32>().add(i * per).read_volatile();
            Some((0..records as usize).map(first).collect())
        }
    }

    /// Rejected records do not wrap the budget: of 128 garbage draws (2^26
    /// vertex instances each once clamped) two run, where a wrapping add
    /// let four; of 600 garbage mesh dispatches 16, not 31.
    #[test]
    fn rejected_records_do_not_wrap_the_budget() {
        let Some(draws) = clamped(0, &[u32::MAX], 128, 1) else {
            return; // no host GPU here
        };
        assert_eq!(draws.iter().filter(|&&count| count != 0).count(), 2);
        let meshes = clamped(10, &[u32::MAX], 600, 1).unwrap();
        assert_eq!(meshes.iter().filter(|&&groups| groups != 0).count(), 16);
    }

    /// The budget goes to the first records, in order: of 200 draws of
    /// 3 * 2^18 vertices the first 170 run (it ends inside the third tile);
    /// small records that all fit all run.
    #[test]
    fn the_budget_goes_to_the_first_records() {
        let Some(draws) = clamped(0, &[3 << 18, 1, 0, 0], 200, 1) else {
            return; // no host GPU here
        };
        assert!(draws[..170].iter().all(|&count| count != 0));
        assert!(draws[170..].iter().all(|&count| count == 0));
        let small = clamped(0, &[1], 1 << 16, 1).unwrap();
        assert!(small.iter().all(|&count| count == 1));
    }

    /// A record that does not fit ends the budget: after two draws of
    /// 3 * 2^24 vertex instances a third takes what is left, and the small
    /// ones after it run empty.
    #[test]
    fn a_record_that_does_not_fit_ends_the_budget() {
        let mut words = [1 << 24, 3, 0, 0].repeat(3);
        words.extend([3, 1, 0, 0].repeat(6));
        let Some(draws) = clamped(0, &words, 8, 1) else {
            return; // no host GPU here
        };
        let ran: Vec<bool> = draws.iter().map(|&count| count != 0).collect();
        assert_eq!(ran, [true, true, false, false, false, false, false, false]);
    }

    /// Clamps `records` draws made by repeating `words` with the clamp `c`
    /// in one list: each record's first word after, and the list's budget
    /// words then (spent, records refused, the largest cost of one).
    fn clamped_by(c: &super::Clamp, words: &[u32], records: u32) -> Option<(Vec<u32>, [u32; 3])> {
        let host = super::host()?;
        let all = 4 * records as usize;
        let (buffer, data) = host.shared_buffer(all as u64 * 4).unwrap();
        let data = data.cast::<u32>();
        let list = host.new_list().unwrap();
        // SAFETY: our mapped buffer, written before the list runs and read
        // after it has; live buffers.
        unsafe {
            for at in 0..all {
                data.add(at).write_volatile(words[at % words.len()]);
            }
            let out = super::bound_with(c, &list, buffer.GetGPUVirtualAddress(), (0, 16, records), None)?;
            super::done(&list, &out);
            list.close();
            host.execute(&[&list]);
            let mut out_data = std::ptr::null_mut();
            out.Map(0, None, Some(&mut out_data)).unwrap();
            let first = (0..records as usize).map(|i| out_data.cast::<u32>().add(i * 4).read_volatile());
            Some((first.collect(), list.budget_words()?))
        }
    }

    /// `VICTORY_INDIRECT_REST=0`: a record that does not fit takes nothing,
    /// and the records after it that fit run; by default it takes the rest,
    /// as before. In both forms of the clamp (the one in use, and the one
    /// for Wine's compiler); the list's budget words count the records that
    /// ran empty and keep the largest cost of one.
    #[test]
    fn without_rest_a_record_that_does_not_fit_takes_nothing() {
        // Two draws of 3 * 2^24 vertex instances, a third that does not fit
        // in what they leave, then five of 3.
        const BIG: u32 = 3 << 24;
        let mut words = [1 << 24, 3, 0, 0].repeat(3);
        words.extend([3, 1, 0, 0].repeat(5));
        let words_form = super::make_words().ok();
        let forms: Vec<&super::Clamp> = [super::clamp(), words_form.as_ref()].into_iter().flatten().collect();
        for c in forms {
            let form = if c.words { "one-thread" } else { "64-thread" };
            let (draws, notes) = super::with_rest(true, || clamped_by(c, &words, 8)).unwrap();
            let ran: Vec<bool> = draws.iter().map(|&count| count != 0).collect();
            assert_eq!(ran, [true, true, false, false, false, false, false, false], "{form}, rest");
            assert_eq!(notes, [1 << 27, 6, BIG], "{form}, rest: spent, refused, largest");
            let (draws, notes) = super::with_rest(false, || clamped_by(c, &words, 8)).unwrap();
            let ran: Vec<bool> = draws.iter().map(|&count| count != 0).collect();
            assert_eq!(ran, [true, true, false, true, true, true, true, true], "{form}, no rest");
            assert_eq!(notes, [2 * BIG + 15, 1, BIG], "{form}, no rest: spent, refused, largest");
        }
    }

    /// Two lists clamping into their own argument buffers, run in either
    /// order: every barrier starts from the buffer's current state (the
    /// debug layer's rule; runs light19 and light21 had the title's GPU
    /// heap moved to unordered access under the input assembler), the
    /// title's copy is never transitioned, and all end common.
    #[test]
    fn argument_buffers_move_from_their_current_states() {
        use crate::host::tests::{issued, replay};
        use windows::core::Interface;
        let Some(host) = super::host() else {
            return; // no host GPU here
        };
        let (title, data) = host.shared_buffer(1 << 16).unwrap();
        // SAFETY: our mapped buffer; a live buffer.
        let gpu = unsafe {
            data.cast::<[u32; 3]>().write_volatile([70_000, 1, 1]);
            title.GetGPUVirtualAddress()
        };
        let key = |r: &super::ID3D12Resource| r.as_raw() as usize;
        for a_first in [true, false] {
            let lists = [host.new_list().unwrap(), host.new_list().unwrap()];
            issued();
            let recorded: Vec<_> = lists
                .iter()
                .map(|l| {
                    let out = super::bound(l, gpu, (2, 12, 1), None).unwrap();
                    super::done(l, &out);
                    l.close();
                    (out, issued())
                })
                .collect();
            let order = if a_first { [0, 1] } else { [1, 0] };
            host.execute(&[&lists[order[0]], &lists[order[1]]]);
            let mut run = issued();
            run.extend(order.iter().flat_map(|&i| recorded[i].1.clone()));
            let mut states: std::collections::HashMap<usize, u32> =
                [key(&title), key(&recorded[0].0), key(&recorded[1].0)].into_iter().map(|k| (k, 0)).collect();
            replay(&run, &mut states).unwrap();
            assert!(run.iter().all(|t| t.0 != key(&title)), "the title's copy is never transitioned");
            assert!(states.values().all(|&s| s == 0), "all common again");
            for (out, _) in &recorded {
                let mut p = std::ptr::null_mut();
                // SAFETY: a mapped buffer of ours, the lists have run.
                let clamped = unsafe {
                    out.Map(0, None, Some(&mut p)).unwrap();
                    p.cast::<[u32; 3]>().read_volatile()
                };
                assert_eq!(clamped, [70_000.min(super::widest()), 1, 1]);
            }
            // SAFETY: as above.
            assert_eq!(unsafe { data.cast::<[u32; 3]>().read_volatile() }, [70_000, 1, 1], "the title's copy as written");
        }
    }

    /// The budget is the list's: a second execution of the same records
    /// finds it spent, and they all run empty.
    #[test]
    fn a_spent_budget_stays_spent() {
        let Some(twice) = clamped(1, &[u32::MAX], 64, 2) else {
            return; // no host GPU here
        };
        assert!(twice.iter().all(|&count| count == 0));
    }

    /// The walk stops at the count: of 128 garbage draws under a count of 3
    /// the first two run and the third runs empty, as they do without one,
    /// and the others are never read (the argument buffer's fresh words stay
    /// zero). A count above the records changes nothing; a count of zero
    /// walks none.
    #[test]
    fn the_walk_stops_at_the_count() {
        let Some(under) = clamped_under(0, &[u32::MAX], 128, 1, Some(3)) else {
            return; // no host GPU here
        };
        assert_eq!(under[..3], [1 << 24, 1 << 24, 0]);
        assert!(under[3..].iter().all(|&count| count == 0));
        let all = clamped(0, &[u32::MAX], 128, 1).unwrap();
        assert_eq!(under[..3], all[..3]);
        let above = clamped_under(0, &[u32::MAX], 128, 1, Some(1 << 20)).unwrap();
        assert_eq!(above, all);
        let none = clamped_under(0, &[u32::MAX], 128, 1, Some(0)).unwrap();
        assert!(none.iter().all(|&count| count == 0));
    }

    /// Only the records that run are charged to the budget: after a call
    /// under a count of 1 a second finds room for that record again, where
    /// the same draws with no count spent it all on records that never ran.
    #[test]
    fn records_past_the_count_are_not_charged() {
        let Some(twice) = clamped_under(0, &[u32::MAX], 128, 2, Some(1)) else {
            return; // no host GPU here
        };
        assert_eq!(twice[0], 1 << 24);
        let spent = clamped(0, &[u32::MAX], 128, 2).unwrap();
        assert!(spent.iter().all(|&count| count == 0));
    }

    /// The groups of one indirect dispatch of `groups` x 1 x 1 that run on
    /// the host, through the clamp when `clamped`, else straight from the
    /// record. Each group marks its own word. `None` without a host GPU.
    fn groups_that_run(groups: u32, clamped: bool) -> Option<usize> {
        use super::*;
        use crate::compute::Param;
        const MARK: &str = r#"
RWByteAddressBuffer marks : register(u0);
[numthreads(1, 1, 1)]
void main(uint3 g : SV_GroupID) {
    marks.Store(g.x * 4, 1);
}
"#;
        let host = host()?;
        let (root, pso) =
            crate::compute::pipeline(MARK, s!("marks"), 0, &[Param::Uav { register: 0 }]).unwrap();
        let (record, words) = host.shared_buffer(12).unwrap();
        let (marks, seen) = host.shared_buffer(u64::from(groups) * 4).unwrap();
        let argument = D3D12_INDIRECT_ARGUMENT_DESC {
            Type: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH,
            ..Default::default()
        };
        let desc = D3D12_COMMAND_SIGNATURE_DESC {
            ByteStride: 12,
            NumArgumentDescs: 1,
            pArgumentDescs: &argument,
            NodeMask: 0,
        };
        let list = host.new_list().unwrap();
        // SAFETY: our mapped buffers, written before the list runs and read
        // after it has; our pipeline, signature and buffers.
        unsafe {
            let mut signature: Option<ID3D12CommandSignature> = None;
            host.device
                .CreateCommandSignature(&desc, None::<&ID3D12RootSignature>, &mut signature)
                .unwrap();
            let signature = signature.unwrap();
            words.cast::<[u32; 3]>().write_volatile([groups, 1, 1]);
            std::ptr::write_bytes(seen, 0, groups as usize * 4);
            let arguments = if clamped {
                bound(&list, record.GetGPUVirtualAddress(), (2, 12, 1), None).unwrap()
            } else {
                list.list.ResourceBarrier(&[transition(
                    &record,
                    D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                )]);
                record.clone()
            };
            let l = &list.list;
            l.SetComputeRootSignature(&root);
            l.SetPipelineState(&pso);
            l.SetComputeRootUnorderedAccessView(0, marks.GetGPUVirtualAddress());
            l.ExecuteIndirect(&signature, 1, &arguments, 0, None, 0);
            if clamped {
                done(&list, &arguments);
            } else {
                l.ResourceBarrier(&[transition(
                    &record,
                    D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                    D3D12_RESOURCE_STATE_COMMON,
                )]);
            }
            list.close();
            host.execute(&[&list]);
            let seen = seen.cast::<u32>();
            Some(
                (0..groups as usize)
                    .filter(|&i| seen.add(i).read_volatile() != 0)
                    .count(),
            )
        }
    }

    /// A tile pass of the title (67,440 groups, one class of its 8x4 tiles at
    /// 2560x1440) runs every group where the host runs dispatches that wide,
    /// and its first 65,535 elsewhere. The host runs the widest dispatch the
    /// clamp lets through, so a host that stops running them fails here.
    #[test]
    fn a_wide_tile_pass_runs_every_group_the_host_runs() {
        let Some(ran) = groups_that_run(67_440, true) else {
            return; // no host GPU here
        };
        let widest = super::widest();
        assert_eq!(ran, 67_440.min(widest) as usize);
        assert_eq!(
            groups_that_run(widest, false).unwrap(),
            widest as usize,
            "the host runs the widest dispatch"
        );
        assert_eq!(
            groups_that_run(widest, true).unwrap(),
            widest as usize,
            "the clamp lets it through"
        );
    }

    /// Dispatches wider than [`super::widest`] are cut to 65,535 groups in x
    /// as before, and one whose groups pass 2^20 in all runs empty, also
    /// where x times y would wrap 32 bits.
    #[test]
    fn dispatches_past_the_bounds_are_cut() {
        let widest = super::widest();
        let Some(past) = clamped(2, &[widest + 1, 1, 1], 1, 1) else {
            return; // no host GPU here
        };
        assert_eq!(past, [65_535]);
        assert_eq!(clamped(2, &[widest, 1, 1], 1, 1).unwrap(), [widest]);
        // Past 2^20 groups in all: 65,535 by 17, 2^10 by 2^10 by 2, and
        // 2^20 by 4,096, whose x * y wraps 32 bits to zero.
        assert_eq!(clamped(2, &[65_535, 17, 1], 1, 1).unwrap(), [0]);
        assert_eq!(clamped(2, &[1 << 10, 1 << 10, 2], 1, 1).unwrap(), [0]);
        assert_eq!(clamped(2, &[1 << 20, 4_096, 1], 1, 1).unwrap(), [0]);
    }

    #[test]
    fn batch_clamps_env_toggle_defaults_on() {
        use std::ffi::OsStr;
        assert!(super::batch_clamps_enabled_value(None));
        assert!(super::batch_clamps_enabled_value(Some(OsStr::new("1"))));
        assert!(super::batch_clamps_enabled_value(Some(OsStr::new("yes"))));
        assert!(!super::batch_clamps_enabled_value(Some(OsStr::new("0"))));
        super::with_batch_clamps(false, || {
            assert!(!super::batch_clamps_enabled());
            super::with_batch_clamps(true, || {
                assert!(super::batch_clamps_enabled());
            });
            assert!(!super::batch_clamps_enabled());
        });
    }

    #[test]
    fn write_hazard_tracks_overlaps_coalescing_and_order() {
        let mut h = crate::host::WriteHazard::default();
        assert!(h.can_hoist(0x1000, 32, None));
        h.note_write(0x1000, 0); // zero-length writes nothing
        assert!(h.can_hoist(0x1000, 32, None));

        // Disjoint writes and boundary checks.
        h.note_write(0x2000, 16);
        h.note_write(0x1000, 16);
        assert!(h.can_hoist(0x1010, 0x0FF0, None), "adjacent ranges do not overlap");
        assert!(!h.can_hoist(0x100C, 16, None), "partial head overlap");
        assert!(!h.can_hoist(0x0FF8, 16, None), "partial tail overlap");
        assert!(!h.can_hoist(0x3000, 16, Some(0x200C)), "count word overlap");
        assert!(h.can_hoist(0x3000, 16, Some(0x2010)), "count word right after write");

        // Coalescing bridging write merges [0x1000, 0x1010) and [0x2000, 0x2010).
        h.note_write(0x1010, 0x0FF0);
        assert!(!h.can_hoist(0x1800, 4, None));

        // Inline clamp blocks later hoisting to preserve sequential budget order.
        let mut h2 = crate::host::WriteHazard::default();
        assert!(h2.can_hoist(0x4000, 16, None));
        h2.note_inline();
        assert!(!h2.can_hoist(0x4000, 16, None));
        h2.clear();
        assert!(h2.can_hoist(0x4000, 16, None));

        // Unknown GPU write (bindless heap UAV / memory writes) blocks everything until clear.
        h2.note_unknown();
        assert!(!h2.can_hoist(0x9000, 16, None));
        h2.clear();
        assert!(h2.can_hoist(0x9000, 16, None));
    }

    #[test]
    fn write_hazard_epochs_count_writes_from_the_next_barrier() {
        let mut h = crate::host::WriteHazard::default();
        h.set_epochs(true);
        // A write and an unknown write with no barrier after them hold
        // nothing back.
        h.note_write(0x1000, 16);
        h.note_unknown();
        assert!(h.can_hoist(0x1000, 16, None));
        // The barrier orders them before what follows.
        h.note_order();
        assert!(!h.can_hoist(0x9000, 16, None), "the unknown write counts now");
        h.clear();
        h.note_write(0x1000, 16);
        h.note_order();
        assert!(!h.can_hoist(0x1000, 16, None));
        assert!(h.can_hoist(0x2000, 16, None));

        // Cuts: after an inline clamp, an unknown write the title has not
        // ordered yet (a draw writing through the heap) keeps the run going.
        let mut c = crate::host::WriteHazard::default();
        c.set_epochs(true);
        c.note_unknown();
        c.note_order();
        c.note_inline();
        c.note_unknown();
        assert!(c.cut_helps(0x1000, 16, None), "unordered: holds back nothing");
        c.note_order();
        assert!(!c.cut_helps(0x1000, 16, None), "ordered after the clamp: a new hazard");
        // A write from before the last inline clamp, ordered after it, is
        // not a new hazard for the run.
        let mut d = crate::host::WriteHazard::default();
        d.set_epochs(true);
        d.note_unknown();
        d.note_order();
        d.note_write(0x5000, 16);
        d.note_inline();
        d.note_order();
        assert!(d.cut_helps(0x5000, 16, None));
        assert!(!d.can_hoist(0x5000, 16, None));

        // Off again: pending writes count at once.
        let mut e = crate::host::WriteHazard::default();
        e.set_epochs(true);
        e.note_write(0x7000, 16);
        e.set_epochs(false);
        assert!(!e.can_hoist(0x7000, 16, None));
    }

    /// A batch of hoisted clamps in one prelude produces bit-for-bit identical
    /// clamped words and sequential budget accounting as inline clamps across
    /// kinds (draw, indexed, dispatch, mesh), count buffers, and budget
    /// exhaustion.
    #[test]
    fn hoisted_batch_matches_inline_across_kinds_counts_and_budget() {
        let Some(host) = wine_host() else {
            return; // no host GPU here
        };
        struct Case {
            kind: u32,
            stride: u32,
            records: u32,
            words: Vec<u32>,
            count: Option<u32>,
        }
        let cases = vec![
            Case {
                kind: 0,
                stride: 16,
                records: 3,
                words: vec![
                    12, 2, 0, 0,
                    1 << 25, 10, 1, 2, // vertex count clamped to 2^24, instances clamped to 4
                    5, 1, 3, 4,
                ],
                count: None,
            },
            Case {
                kind: 1,
                stride: 20,
                records: 4,
                words: vec![
                    100, 3, 7, 8, 9,
                    u32::MAX, u32::MAX, 1, 2, 3, // past-count: untouched
                    u32::MAX, u32::MAX, 4, 5, 6,
                    u32::MAX, u32::MAX, 7, 8, 9,
                ],
                count: Some(1),
            },
            Case {
                kind: 2,
                stride: 12,
                records: 2,
                words: vec![
                    super::widest() + 5, 1, 1, // cut to 65535
                    128, 2, 1,
                ],
                count: None,
            },
            Case {
                kind: 10,
                stride: 12,
                records: 2,
                words: vec![
                    100, 5, 3, // y,z clamped to 1
                    70_000, 1, 1, // x clamped to 65535
                ],
                count: None,
            },
            // Exhausts the remaining list budget across the two records.
            Case {
                kind: 0,
                stride: 16,
                records: 4,
                words: vec![
                    1 << 24, 4, 0, 0,
                    1 << 24, 4, 0, 0,
                    3, 1, 0, 0,
                    3, 1, 0, 0,
                ],
                count: None,
            },
        ];

        let mut inputs = Vec::new();
        for case in &cases {
            let (src, src_ptr) = host.shared_buffer((case.words.len() * 4) as u64).unwrap();
            let (cnt, cnt_ptr) = host.shared_buffer(4).unwrap();
            // SAFETY: our mapped buffers, written before submission.
            unsafe {
                for (i, &w) in case.words.iter().enumerate() {
                    src_ptr.cast::<u32>().add(i).write_volatile(w);
                }
                cnt_ptr.cast::<u32>().write_volatile(case.count.unwrap_or(0));
            }
            inputs.push((src, cnt));
        }

        // 1. Run hoisted in one prelude: as a batch of single clamps, then
        //    as gather passes (`VICTORY_CLAMP_GATHER`).
        let hoisted = |gather: bool| {
            super::with_clamp_gather(gather, || {
                let _ = super::take_clamps();
                let hoisted_list = host.new_list().unwrap();
                let mut hoisted_outs = Vec::new();
                for (case, (src, cnt)) in cases.iter().zip(&inputs) {
                    // SAFETY: live buffers.
                    let (src_gpu, cnt_gpu) = unsafe {
                        (
                            src.GetGPUVirtualAddress(),
                            case.count.map(|_| cnt.GetGPUVirtualAddress()),
                        )
                    };
                    let out = super::enqueue(
                        &hoisted_list,
                        src_gpu,
                        (case.kind, case.stride, case.records),
                        cnt_gpu,
                    )
                    .expect("hoisted clamp enqueued");
                    hoisted_outs.push(out);
                }
                hoisted_list.close();
                host.execute(&[&hoisted_list]);
                let [hoisted_n, inline_n] = super::take_clamps();
                // The counters are global, so a test running at the same time may
                // add to them: the words compared below are the exact check.
                assert!(hoisted_n >= cases.len() as u64, "{hoisted_n} {inline_n}");

                let mut hoisted_words: Vec<Vec<u32>> = Vec::new();
                for (case, (buf, offset)) in cases.iter().zip(&hoisted_outs) {
                    let mut ptr = std::ptr::null_mut();
                    // SAFETY: mapped shared buffer, list has run.
                    unsafe {
                        buf.Map(0, None, Some(&mut ptr)).unwrap();
                        let base = ptr.cast::<u8>().add(*offset as usize).cast::<u32>();
                        let n = case.count.map_or(case.records, |c| c.min(case.records)) as usize
                            * (case.stride as usize / 4);
                        hoisted_words.push((0..n).map(|i| base.add(i).read_volatile()).collect());
                        buf.Unmap(0, None);
                    }
                }
                (hoisted_words, hoisted_list.budget_words().unwrap(), hoisted_list.gather_steps())
            })
        };
        let (hoisted_words, hoisted_budget, steps) = hoisted(false);
        assert_eq!(steps, None, "no gather form while it is off");
        let (gathered_words, gathered_budget, steps) = hoisted(true);
        if cfg!(victory_dxc_clamp) || super::gather_available() {
            // Every call in one pass: five sources (one buffer each), four
            // counted words in the second case's count buffer.
            let steps = steps.expect("a gather form");
            assert_eq!(steps.len(), 1, "{steps:?}");
            assert!(
                matches!(&steps[0], super::GatherStep::Pass { first: 0, rows: 15, sources, .. } if sources.len() == 6),
                "{steps:?}"
            );
        }
        assert_eq!(gathered_words, hoisted_words, "gather passes write what single clamps write");
        assert_eq!(gathered_budget, hoisted_budget, "and charge the budget alike");

        // 2. Run inline in one list, copying each clamped slice out before the
        //    next inline clamp overwrites offset 0.
        let inline_list = host.new_list().unwrap();
        let mut readbacks = Vec::new();
        for (case, (src, cnt)) in cases.iter().zip(&inputs) {
            // SAFETY: live buffers and open list.
            unsafe {
                let src_gpu = src.GetGPUVirtualAddress();
                let cnt_gpu = case.count.map(|_| cnt.GetGPUVirtualAddress());
                let out = super::bound(
                    &inline_list,
                    src_gpu,
                    (case.kind, case.stride, case.records),
                    cnt_gpu,
                )
                .expect("inline clamp");
                let bytes = u64::from(case.stride) * u64::from(case.records);
                let (copy, copy_ptr) = host.shared_buffer(bytes).unwrap();
                inline_list.list.ResourceBarrier(&[super::transition(
                    &out,
                    super::D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                    super::D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                inline_list.list.CopyBufferRegion(&copy, 0, &out, 0, bytes);
                inline_list.list.ResourceBarrier(&[super::transition(
                    &out,
                    super::D3D12_RESOURCE_STATE_COPY_SOURCE,
                    super::D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                )]);
                super::done(&inline_list, &out);
                readbacks.push((copy, copy_ptr));
            }
        }
        inline_list.close();
        host.execute(&[&inline_list]);
        let [hoisted_n, inline_n] = super::take_clamps();
        assert!(inline_n >= cases.len() as u64, "{hoisted_n} {inline_n}");

        for (i, (case, (_buf, ptr))) in cases.iter().zip(&readbacks).enumerate() {
            let n = case.count.map_or(case.records, |c| c.min(case.records)) as usize
                * (case.stride as usize / 4);
            // SAFETY: mapped shared buffer, list has run.
            let inline: Vec<u32> =
                unsafe { (0..n).map(|k| ptr.cast::<u32>().add(k).read_volatile()).collect() };
            assert_eq!(hoisted_words[i], inline, "case {i} kind {}", case.kind);
        }
        assert_eq!(inline_list.budget_words().unwrap(), hoisted_budget, "the budget as inline clamps leave it");
        assert_eq!(host.log_messages(), None);
    }

    /// A window of clamps gives every record what a single clamp of it
    /// gives, in the calls' order (scattered offsets, padded records, a
    /// record over the bounds, the list's budget spent part way), takes
    /// records only while no GPU write is noted, and leaves its buffer
    /// common when the list closes.
    #[test]
    fn a_window_clamps_as_single_clamps_do() {
        let Some(host) = wine_host() else {
            return; // no host GPU here
        };
        const MESH: u32 = 10;
        let stride = 32u32;
        // 24 mesh records at scattered slots: the first over the bounds
        // (x cut to 65,535, y and z to 1), then 22 of 65,535 groups (128
        // threads each: the budget of 2^27 holds 16 of them), and a small
        // one last, which the spent budget empties too.
        let slots: Vec<u32> = (0..24u32).map(|i| (i * 7) % 29).collect();
        let mut words = vec![0u32; 29 * 8];
        for (i, &slot) in slots.iter().enumerate() {
            let at = slot as usize * 8;
            let record = match i {
                0 => [70_000, 3, 2],
                23 => [5, 1, 1],
                _ => [65_535, 1, 1],
            };
            words[at..at + 3].copy_from_slice(&record);
        }
        let (src, ptr) = host.shared_buffer((words.len() * 4) as u64).unwrap();
        // SAFETY: our mapped buffer, written before any list runs.
        unsafe {
            for (i, &w) in words.iter().enumerate() {
                ptr.cast::<u32>().add(i).write_volatile(w);
            }
        }
        // SAFETY: a live buffer.
        let base = unsafe { src.GetGPUVirtualAddress() };
        let read = |list: &crate::host::HostList, out: &super::ID3D12Resource, at: u64| {
            let (copy, copy_ptr) = host.shared_buffer(16).unwrap();
            // SAFETY: an open list, live buffers.
            unsafe {
                list.list.ResourceBarrier(&[super::transition(
                    out,
                    super::D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                    super::D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                list.list.CopyBufferRegion(&copy, 0, out, at, 12);
                list.list.ResourceBarrier(&[super::transition(
                    out,
                    super::D3D12_RESOURCE_STATE_COPY_SOURCE,
                    super::D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                )]);
            }
            (copy, copy_ptr)
        };
        let words_of = |ptr: *mut u8| -> [u32; 3] {
            // SAFETY: a mapped buffer of 16 bytes, its list has run.
            std::array::from_fn(|k| unsafe { ptr.cast::<u32>().add(k).read_volatile() })
        };

        // Windowed: one pass, every later call joins.
        let list = host.new_list().unwrap();
        let mut taken = Vec::new();
        let mut passes = 0;
        for &slot in &slots {
            let (out, at, opened) =
                super::windowed(&list, (base, u64::from(slot * stride)), (MESH, stride)).expect("a window");
            passes += usize::from(opened);
            assert_eq!(at, taken.len() as u64 * u64::from(stride), "slots in call order");
            taken.push((out, at));
        }
        assert_eq!(passes, 1, "one pass for the run");
        let copies: Vec<_> = taken.iter().map(|(out, at)| read(&list, out, *at)).collect();
        list.close();
        host.execute(&[&list]);
        let windowed: Vec<[u32; 3]> = copies.iter().map(|(_, p)| words_of(*p)).collect();

        // Single clamps, one after the other in one list.
        let list = host.new_list().unwrap();
        let mut copies = Vec::new();
        for &slot in &slots {
            let out = super::bound(&list, base + u64::from(slot * stride), (MESH, stride, 1), None).expect("a clamp");
            copies.push(read(&list, &out, 0));
            super::done(&list, &out);
        }
        list.close();
        host.execute(&[&list]);
        let single: Vec<[u32; 3]> = copies.iter().map(|(_, p)| words_of(*p)).collect();
        assert_eq!(windowed, single);
        assert_eq!(single[0], [65_535, 1, 1]);
        assert_eq!(single[15], [65_535, 1, 1], "16 records fit the budget");
        assert_eq!(single[16], [0, 1, 1], "the 17th takes what is left");
        assert_eq!(single[23], [0, 1, 1], "and those after it run empty");

        // The same calls hoisted into the prelude, as a batch of single
        // clamps and as one gather pass (`VICTORY_CLAMP_GATHER`): the same
        // words, in the calls' order.
        for gather in [false, true] {
            let (hoisted, steps) = super::with_clamp_gather(gather, || {
                let list = host.new_list().unwrap();
                let outs: Vec<_> = slots
                    .iter()
                    .map(|&slot| {
                        super::enqueue_in(&list, (base, u64::from(slot * stride)), (MESH, stride, 1), None)
                            .expect("a hoisted clamp")
                    })
                    .collect();
                list.close();
                host.execute(&[&list]);
                let words: Vec<[u32; 3]> = outs
                    .iter()
                    .map(|(out, at)| {
                        let mut p = std::ptr::null_mut();
                        // SAFETY: a mapped buffer of ours, the list has run.
                        unsafe {
                            out.Map(0, None, Some(&mut p)).unwrap();
                            let w = p.cast::<u8>().add(*at as usize).cast::<[u32; 3]>().read_volatile();
                            out.Unmap(0, None);
                            w
                        }
                    })
                    .collect();
                (words, list.gather_steps())
            });
            assert_eq!(hoisted, single, "hoisted, gather {gather}");
            if gather && (cfg!(victory_dxc_clamp) || super::gather_available()) {
                let steps = steps.expect("a gather form");
                assert!(
                    matches!(&steps[..], [super::GatherStep::Pass { first: 0, rows: 24, sources, .. }] if *sources == [base]),
                    "one pass, one source: {steps:?}"
                );
            } else if !gather {
                assert_eq!(steps, None);
            }
        }

        // A GPU write the list notes ends the window; a single clamp ends
        // it too; both leave the buffer in its state for the next use.
        let list = host.new_list().unwrap();
        let (_, _, opened) = super::windowed(&list, (base, 0), (MESH, stride)).unwrap();
        assert!(opened);
        let (_, _, opened) = super::windowed(&list, (base, 32), (MESH, stride)).unwrap();
        assert!(!opened);
        list.note_unknown_gpu_write();
        let (_, _, opened) = super::windowed(&list, (base, 64), (MESH, stride)).unwrap();
        assert!(opened, "a write since the window opened");
        let (_, _, opened) = super::windowed(&list, (base, 64), (0, stride)).unwrap();
        assert!(opened, "another kind");
        let out = super::bound(&list, base, (MESH, stride, 1), None).unwrap();
        super::done(&list, &out);
        let (_, _, opened) = super::windowed(&list, (base, 96), (MESH, stride)).unwrap();
        assert!(opened, "after a single clamp");
        list.close();
        host.execute(&[&list]);
        assert_eq!(host.log_messages(), None);
    }

    /// The gather form plans a prelude's calls in their order: one pass
    /// until a ninth source or another destination, a call of more than
    /// `GATHER_RECORDS` records on its own between passes, a count word in
    /// its records' buffer read through the same source.
    #[test]
    fn plan_gather_keeps_the_calls_order_and_splits_only_where_it_must() {
        use super::{GatherStep, PendingClamp};
        let call = |src_base: u64, offset: u64, (kind, stride, records): (u32, u32, u32), dst: u64| PendingClamp {
            src_gpu: src_base + offset,
            dst_gpu: 0x10_0000 + dst,
            count_gpu: None,
            kind,
            stride,
            records,
            src_base,
            dst_base: 0x10_0000,
            count_base: None,
        };
        // Two sources, one destination: one pass, rows in order.
        let calls = [
            call(0x1000, 32, (10, 12, 1), 0),
            call(0x9000, 8, (0, 16, 2), 16),
            call(0x1000, 0, (10, 12, 1), 48),
            call(0x1000, 0, (10, 12, 0), 64),
        ];
        let (rows, steps) = super::plan_gather(&calls);
        assert_eq!(steps, [GatherStep::Pass { first: 0, rows: 4, dest: 0x10_0000, sources: vec![0x1000, 0x9000] }]);
        assert_eq!(
            rows,
            [
                [10 | 15 << 8, 32, 0, 0],
                [1 << 4 | 15 << 8, 8, 16, 0],
                [1 << 4 | 15 << 8 | 1 << 12, 24, 32, 0],
                [10 | 15 << 8, 0, 48, 0],
            ],
            "kind, source, no count and index; offsets in the source and the destination"
        );

        // Nine sources: a second pass from the ninth; a call too long for
        // rows keeps its own dispatch between passes; another destination
        // buffer starts a pass.
        let mut calls: Vec<PendingClamp> = (0..9).map(|s| call(0x1_0000 * (s + 1), 0, (10, 12, 1), 16 * s)).collect();
        calls.push(call(0x1_0000, 0, (0, 16, super::GATHER_RECORDS + 1), 0x1000));
        let mut other = call(0x1_0000, 0, (10, 12, 1), 0);
        other.dst_base = 0x20_0000;
        other.dst_gpu = 0x20_0000;
        calls.push(other);
        calls.push(call(0x1_0000, 0, (10, 12, 1), 0x2000));
        let (rows, steps) = super::plan_gather(&calls);
        assert_eq!(rows.len(), 11);
        let shape: Vec<(char, u32, usize)> = steps
            .iter()
            .map(|s| match s {
                GatherStep::Pass { rows, sources, .. } => ('p', *rows, sources.len()),
                GatherStep::Single(i) => ('s', 0, *i),
            })
            .collect();
        assert_eq!(shape, [('p', 8, 8), ('p', 1, 1), ('s', 0, 9), ('p', 1, 1), ('p', 1, 1)]);
        assert!(matches!(&steps[1], GatherStep::Pass { first: 8, .. }), "{steps:?}");
        assert!(matches!(&steps[3], GatherStep::Pass { dest: 0x20_0000, .. }), "{steps:?}");

        // A count word: in its own buffer it takes a source, in the
        // records' buffer it shares theirs.
        let mut counted = call(0x1000, 0, (1, 20, 3), 0);
        counted.count_gpu = Some(0x7004);
        counted.count_base = Some(0x7000);
        let mut inside = call(0x1000, 64, (1, 20, 2), 64);
        inside.count_gpu = Some(0x1000 + 512);
        inside.count_base = Some(0x1000);
        let (rows, steps) = super::plan_gather(&[counted, inside]);
        assert_eq!(steps, [GatherStep::Pass { first: 0, rows: 5, dest: 0x10_0000, sources: vec![0x1000, 0x7000] }]);
        assert_eq!(rows[2], [1 | 1 << 8 | 2 << 12, 40, 40, 4], "count in source 1 at byte 4");
        assert_eq!(rows[4], [1 | 1 << 12, 84, 84, 512], "count in the records' own source");
    }

    /// A prelude of many calls (ten sources, every kind, counted calls,
    /// one call too long for a pass, the budget spent part way) clamps
    /// alike as gather passes and as single clamps: every word each call
    /// reads, and the list's budget words, with and without `rest`.
    #[test]
    fn a_gather_pass_clamps_a_prelude_as_its_single_clamps_do() {
        let Some(host) = wine_host() else {
            return; // no host GPU here
        };
        // (source, offset, kind, stride, records, count)
        struct Call {
            source: usize,
            offset: u64,
            kind: u32,
            stride: u32,
            records: u32,
            count: Option<(Option<usize>, u64, u32)>,
        }
        const SOURCES: usize = 10;
        const SIZE: u64 = 64 << 10;
        let kinds = [(0u32, 16u32), (1, 20), (2, 12), (10, 12), (10, 32)];
        let mut calls = Vec::new();
        let mut next = [0u64; SOURCES];
        for i in 0..90usize {
            let (kind, stride) = kinds[i % kinds.len()];
            let records = match i {
                30 => 100,
                13 => 5,
                _ if i % 7 == 0 => 3,
                _ => 1,
            };
            // Runs of calls on one buffer, two buffers taking turns in some.
            let source = (i / 9 + (i % 2) * usize::from(i % 4 == 1)) % SOURCES;
            let offset = next[source];
            next[source] += u64::from(stride) * u64::from(records) + 8 * (i as u64 % 3);
            let count = match i {
                // A count word in a buffer of its own, and in the records' buffer.
                13 => Some((None, 0, 2)),
                21 => Some((Some(source), SIZE - 64, 1)),
                55 => Some((None, 4, 0)),
                _ => None,
            };
            calls.push(Call { source, offset, kind, stride, records, count });
        }
        let (counts, count_words) = host.shared_buffer(16).unwrap();
        let sources: Vec<_> = (0..SOURCES).map(|_| host.shared_buffer(SIZE).unwrap()).collect();
        let mut state = 7u32;
        // SAFETY: our mapped buffers, written before any list runs.
        unsafe {
            for (_, data) in &sources {
                for w in 0..(SIZE / 4) as usize {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    // Mostly small values, now and then a wild one, and
                    // full-width mesh dispatches often enough to spend
                    // the budget.
                    let word = match state >> 28 {
                        0 => state,
                        1..=4 => 65_535,
                        _ => (state >> 8) % 300,
                    };
                    data.cast::<u32>().add(w).write_volatile(word);
                }
            }
            for c in &calls {
                if let Some((Some(s), at, n)) = c.count {
                    sources[s].1.add(at as usize).cast::<u32>().write_volatile(n);
                }
            }
            count_words.cast::<u32>().write_volatile(2);
            count_words.cast::<u32>().add(1).write_volatile(0);
        }
        // SAFETY: live buffers.
        let gpu = |s: usize| unsafe { sources[s].0.GetGPUVirtualAddress() };
        // SAFETY: a live buffer.
        let counts_gpu = unsafe { counts.GetGPUVirtualAddress() };
        let run = |gather: bool, rest: bool| {
            super::with_rest(rest, || {
                super::with_clamp_gather(gather, || {
                    let list = host.new_list().unwrap();
                    let outs: Vec<_> = calls
                        .iter()
                        .map(|c| {
                            let count = c.count.map(|(s, at, _)| match s {
                                Some(s) => (gpu(s), at),
                                None => (counts_gpu, at),
                            });
                            super::enqueue_in(&list, (gpu(c.source), c.offset), (c.kind, c.stride, c.records), count)
                                .expect("a hoisted clamp")
                        })
                        .collect();
                    list.close();
                    host.execute(&[&list]);
                    let words: Vec<Vec<u32>> = calls
                        .iter()
                        .zip(&outs)
                        .map(|(c, (out, at))| {
                            let walked = c.count.map_or(c.records, |(_, _, n)| n.min(c.records));
                            let n = walked as usize * c.stride as usize / 4;
                            let mut p = std::ptr::null_mut();
                            // SAFETY: a mapped buffer of ours, the list has run.
                            unsafe {
                                out.Map(0, None, Some(&mut p)).unwrap();
                                let base = p.cast::<u8>().add(*at as usize).cast::<u32>();
                                let w = (0..n).map(|k| base.add(k).read_volatile()).collect();
                                out.Unmap(0, None);
                                w
                            }
                        })
                        .collect();
                    (words, list.budget_words().unwrap(), list.gather_steps())
                })
            })
        };
        for rest in [true, false] {
            let (single, single_budget, _) = run(false, rest);
            let (gathered, gathered_budget, steps) = run(true, rest);
            assert!(single_budget[1] > 0, "the budget runs out part way (rest {rest}): {single_budget:?}");
            for (i, (a, b)) in single.iter().zip(&gathered).enumerate() {
                assert_eq!(a, b, "call {i} (rest {rest})");
            }
            assert_eq!(gathered_budget, single_budget, "budget words (rest {rest})");
            if cfg!(victory_dxc_clamp) || super::gather_available() {
                let steps = steps.expect("a gather form");
                let singles: Vec<usize> = steps
                    .iter()
                    .filter_map(|s| match s {
                        super::GatherStep::Single(i) => Some(*i),
                        super::GatherStep::Pass { .. } => None,
                    })
                    .collect();
                assert_eq!(singles, [30], "only the long call keeps its own dispatch: {steps:?}");
                // Eleven buffers (ten sources, the count buffer), eight a
                // pass, and the long call between: four passes at most.
                assert!(steps.len() <= 5, "{} steps for 90 calls: {steps:?}", steps.len());
            }
        }
        assert_eq!(host.log_messages(), None);
    }

    /// Hoisted argument buffers transition cleanly COMMON -> UAV ->
    /// INDIRECT_ARGUMENT in prelude and INDIRECT_ARGUMENT -> COMMON at close,
    /// in any submission order, across re-submission of a closed list, and
    /// across list reset and reuse.
    #[test]
    fn hoisted_argument_buffers_transition_resubmit_and_reset_cleanly() {
        // As a batch of single clamps, then as gather passes.
        for gather in [false, true] {
            super::with_clamp_gather(gather, hoisted_argument_buffers_transition_resubmit_and_reset_cleanly_in);
        }
    }

    fn hoisted_argument_buffers_transition_resubmit_and_reset_cleanly_in() {
        use crate::host::tests::{issued, replay};
        use windows::core::Interface;
        let Some(host) = wine_host() else {
            return; // no host GPU here
        };
        let (title, data) = host.shared_buffer(64).unwrap();
        // SAFETY: mapped buffer.
        let gpu = unsafe {
            data.cast::<[u32; 3]>().write_volatile([123, 1, 1]);
            title.GetGPUVirtualAddress()
        };
        let key = |r: &super::ID3D12Resource| r.as_raw() as usize;

        let list = host.new_list().unwrap();
        let _ = issued();
        let (out1, off1) = super::enqueue(&list, gpu, (2, 12, 1), None).unwrap();
        let (out2, off2) = super::enqueue(&list, gpu, (2, 12, 1), None).unwrap();
        assert_eq!(key(&out1), key(&out2), "small clamps pack into one chunk");
        assert_ne!(off1, off2, "hoisted clamps get disjoint offsets");
        list.close();
        let close_transitions = issued();

        // Execute once: prelude transitions happen during execute().
        host.execute(&[&list]);
        let prelude_transitions = issued();
        let mut run = prelude_transitions;
        run.extend_from_slice(&close_transitions);
        let mut states: std::collections::HashMap<usize, u32> =
            [(key(&title), 0), (key(&out1), 0)].into_iter().collect();
        replay(&run, &mut states).unwrap();
        assert!(run.iter().all(|t| t.0 != key(&title)), "title copy never transitioned");
        assert_eq!(states[&key(&out1)], 0, "hoisted buffer ends COMMON");

        // Update source and re-submit the SAME closed list without reset.
        // SAFETY: mapped buffer.
        unsafe {
            data.cast::<[u32; 3]>().write_volatile([456, 2, 1]);
        }
        host.execute(&[&list]);
        let mut ptr = std::ptr::null_mut();
        // SAFETY: mapped buffer, list has run.
        unsafe {
            out1.Map(0, None, Some(&mut ptr)).unwrap();
            let got1 = ptr.cast::<u8>().add(off1 as usize).cast::<[u32; 3]>().read_volatile();
            let got2 = ptr.cast::<u8>().add(off2 as usize).cast::<[u32; 3]>().read_volatile();
            out1.Unmap(0, None);
            assert_eq!(got1, [456, 2, 1]);
            assert_eq!(got2, [456, 2, 1]);
        }

        // Reset the list, reuse the chunk for new data, and execute again.
        list.reset();
        // SAFETY: mapped buffer.
        unsafe {
            data.cast::<[u32; 3]>().write_volatile([789, 1, 1]);
        }
        let (reused, off_reused) = super::enqueue(&list, gpu, (2, 12, 1), None).unwrap();
        assert_eq!(key(&reused), key(&out1), "chunk is reused after reset");
        assert_eq!(off_reused, 0, "bump cursor resets to 0");
        list.close();
        host.execute(&[&list]);
        // SAFETY: mapped buffer, list has run.
        unsafe {
            reused.Map(0, None, Some(&mut ptr)).unwrap();
            let got = ptr.cast::<[u32; 3]>().read_volatile();
            reused.Unmap(0, None);
            assert_eq!(got, [789, 1, 1]);
        }
        assert_eq!(host.log_messages(), None);
    }

    /// Multiple hoisted indirect dispatches execute in one list, while a
    /// same-list GPU write into an argument buffer disables hoisting for that
    /// buffer (falling back to inline clamping) without blocking disjoint
    /// buffers, and a mixed hoisted-prefix + inline-suffix list shares its
    /// budget sequentially.
    #[test]
    fn hoisted_indirect_execution_and_same_list_write_hazard() {
        // As a batch of single clamps, then as gather passes.
        for gather in [false, true] {
            super::with_clamp_gather(gather, hoisted_indirect_execution_and_same_list_write_hazard_in);
        }
    }

    fn hoisted_indirect_execution_and_same_list_write_hazard_in() {
        use super::*;
        use crate::compute::Param;
        const MARK: &str = r#"
RWByteAddressBuffer marks : register(u0);
cbuffer Offset : register(b0) { uint base; };
[numthreads(1, 1, 1)]
void main(uint3 g : SV_GroupID) {
    marks.Store((base + g.x) * 4, 1);
}
"#;
        const WRITE_ARGS: &str = r#"
RWByteAddressBuffer outArgs : register(u0);
cbuffer Val : register(b0) { uint gx; uint gy; uint gz; };
[numthreads(1, 1, 1)]
void main() {
    outArgs.Store3(0, uint3(gx, gy, gz));
}
"#;
        let Some(host) = host() else {
            return; // no host GPU here
        };
        let (mark_root, mark_pso) = crate::compute::pipeline(
            MARK,
            s!("mark_batch"),
            0,
            &[Param::Uav { register: 0 }, Param::Constants { register: 0, count: 1 }],
        )
        .unwrap();
        let (write_root, write_pso) = crate::compute::pipeline(
            WRITE_ARGS,
            s!("write_args"),
            0,
            &[Param::Uav { register: 0 }, Param::Constants { register: 0, count: 3 }],
        )
        .unwrap();
        let argument = D3D12_INDIRECT_ARGUMENT_DESC {
            Type: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH,
            ..Default::default()
        };
        let desc = D3D12_COMMAND_SIGNATURE_DESC {
            ByteStride: 12,
            NumArgumentDescs: 1,
            pArgumentDescs: &argument,
            NodeMask: 0,
        };
        // SAFETY: plain command signature creation.
        let signature = unsafe {
            let mut sig: Option<ID3D12CommandSignature> = None;
            host.device
                .CreateCommandSignature(&desc, None::<&ID3D12RootSignature>, &mut sig)
                .unwrap();
            sig.unwrap()
        };

        // Part 1: 4 hoisted indirect dispatches in one list, no PSO re-bind between them.
        let (args_buf, args_ptr) = host.shared_buffer(64).unwrap();
        let (marks_buf, marks_ptr) = host.shared_buffer(64 * 4).unwrap();
        let group_counts = [3u32, 5, 2, 4];
        let bases = [0u32, 8, 16, 24];
        let list = host.new_list().unwrap();
        // SAFETY: mapped buffers, open list, live PSO/root/signature.
        unsafe {
            std::ptr::write_bytes(marks_ptr, 0, 64 * 4);
            for (i, &g) in group_counts.iter().enumerate() {
                args_ptr.cast::<u32>().add(i * 4).write_volatile(g);
                args_ptr.cast::<u32>().add(i * 4 + 1).write_volatile(1);
                args_ptr.cast::<u32>().add(i * 4 + 2).write_volatile(1);
            }
            let args_gpu = args_buf.GetGPUVirtualAddress();
            let l = &list.list;
            l.SetComputeRootSignature(&mark_root);
            l.SetPipelineState(&mark_pso);
            l.SetComputeRootUnorderedAccessView(0, marks_buf.GetGPUVirtualAddress());
            for (i, &base) in bases.iter().enumerate() {
                let (clamped, off) =
                    enqueue(&list, args_gpu + (i as u64) * 16, (2, 12, 1), None).unwrap();
                l.SetComputeRoot32BitConstants(1, 1, (&raw const base).cast(), 0);
                l.ExecuteIndirect(&signature, 1, &clamped, off, None, 0);
            }
            list.close();
            host.execute(&[&list]);
            for (&g, &base) in group_counts.iter().zip(&bases) {
                for k in 0..8u32 {
                    let expected = u32::from(k < g);
                    assert_eq!(
                        marks_ptr.cast::<u32>().add((base + k) as usize).read_volatile(),
                        expected,
                        "hoisted dispatch base={base} k={k}"
                    );
                }
            }
        }

        // Part 2: Same-list GPU write into shadow buffer A blocks hoisting for A
        // (and runs inline with the freshly written args), while disjoint B is
        // still hoistable before the inline clamp runs.
        let backing = vec![0u8; 4096];
        let addr_a = backing.as_ptr() as u64;
        let addr_b = addr_a + 1024;
        crate::shadow::register(addr_a as usize, addr_a, 4096);
        let shadow_a = crate::shadow::find(addr_a, 12).expect("registered shadow");
        let list2 = host.new_list().unwrap();
        // SAFETY: mapped buffers and open list.
        unsafe {
            std::ptr::write_bytes(marks_ptr, 0, 64 * 4);
            // Pre-populate shadow A with stale [1, 1, 1] and shadow B with [4, 1, 1].
            let mut ptr = std::ptr::null_mut();
            shadow_a.buffer.Map(0, None, Some(&mut ptr)).unwrap();
            ptr.cast::<[u32; 3]>().write_volatile([1, 1, 1]);
            ptr.cast::<u8>().add(1024).cast::<[u32; 3]>().write_volatile([4, 1, 1]);
            shadow_a.buffer.Unmap(0, None);

            // GPU dispatch writes [7, 1, 1] into shadow A.
            shadow_a.gpu_writes(&list2, addr_a, 12, false);
            let vals = [7u32, 1, 1];
            let l = &list2.list;
            l.SetComputeRootSignature(&write_root);
            l.SetPipelineState(&write_pso);
            l.SetComputeRootUnorderedAccessView(0, shadow_a.gpu(addr_a));
            l.SetComputeRoot32BitConstants(1, 3, vals.as_ptr().cast(), 0);
            l.Dispatch(1, 1, 1);
            l.ResourceBarrier(&[uav_barrier()]);

            // Disjoint buffer B can still hoist into prelude; buffer A cannot!
            assert!(list2.can_hoist_clamp(addr_b, 12, None));
            assert!(!list2.can_hoist_clamp(addr_a, 12, None));

            // Hoist B first (prefix), then run A inline (suffix).
            let (clamped_b, off_b) =
                enqueue(&list2, shadow_a.gpu(addr_b), (2, 12, 1), None).unwrap();
            l.SetComputeRootSignature(&mark_root);
            l.SetPipelineState(&mark_pso);
            l.SetComputeRootUnorderedAccessView(0, marks_buf.GetGPUVirtualAddress());
            let base_b = 0u32;
            l.SetComputeRoot32BitConstants(1, 1, (&raw const base_b).cast(), 0);
            l.ExecuteIndirect(&signature, 1, &clamped_b, off_b, None, 0);

            let clamped_a = bound(&list2, shadow_a.gpu(addr_a), (2, 12, 1), None).unwrap();
            list2.note_inline_clamp();
            // After an inline clamp, even disjoint B must stay inline for budget order.
            assert!(!list2.can_hoist_clamp(addr_b, 12, None));
            l.SetComputeRootSignature(&mark_root);
            l.SetPipelineState(&mark_pso);
            l.SetComputeRootUnorderedAccessView(0, marks_buf.GetGPUVirtualAddress());
            let base_a = 16u32;
            l.SetComputeRoot32BitConstants(1, 1, (&raw const base_a).cast(), 0);
            l.ExecuteIndirect(&signature, 1, &clamped_a, 0, None, 0);
            done(&list2, &clamped_a);

            list2.close();
            host.execute(&[&list2]);
            for k in 0..8u32 {
                assert_eq!(
                    marks_ptr.cast::<u32>().add(k as usize).read_volatile(),
                    u32::from(k < 4),
                    "hoisted disjoint B k={k}"
                );
                assert_eq!(
                    marks_ptr.cast::<u32>().add((16 + k) as usize).read_volatile(),
                    u32::from(k < 7),
                    "inline hazard A saw GPU-written [7,1,1] k={k}"
                );
            }
        }
        crate::shadow::unregister(addr_a as usize, addr_a);
        assert_eq!(host.log_messages(), None);
    }

    /// A list that mixes a hoisted prefix (in prelude) and an inline suffix
    /// (in the main list) shares the same list budget sequentially across the
    /// prelude -> main list boundary.
    #[test]
    fn hoisted_prefix_and_inline_suffix_share_budget_in_order() {
        // As a batch of single clamps, then as gather passes.
        for gather in [false, true] {
            super::with_clamp_gather(gather, hoisted_prefix_and_inline_suffix_share_budget_in_order_in);
        }
    }

    fn hoisted_prefix_and_inline_suffix_share_budget_in_order_in() {
        let Some(host) = wine_host() else {
            return; // no host GPU here
        };
        // Each record asks for 2^24 * 4 = 2^26 vertex instances (half the 2^27
        // list budget). Two hoisted records exhaust the budget completely, so
        // an inline record after them in the same list must be zeroed.
        let (src, ptr) = host.shared_buffer(32).unwrap();
        let (inline_src, inline_ptr) = host.shared_buffer(16).unwrap();
        // SAFETY: mapped buffers.
        let (src_gpu, inline_gpu) = unsafe {
            let p = ptr.cast::<u32>();
            for i in 0..2 {
                p.add(i * 4).write_volatile(1 << 24);
                p.add(i * 4 + 1).write_volatile(4);
                p.add(i * 4 + 2).write_volatile(0);
                p.add(i * 4 + 3).write_volatile(0);
            }
            let ip = inline_ptr.cast::<u32>();
            ip.add(0).write_volatile(3);
            ip.add(1).write_volatile(1);
            ip.add(2).write_volatile(0);
            ip.add(3).write_volatile(0);
            (src.GetGPUVirtualAddress(), inline_src.GetGPUVirtualAddress())
        };
        let list = host.new_list().unwrap();
        let (hoisted_buf, hoisted_off) = super::enqueue(&list, src_gpu, (0, 16, 2), None).unwrap();
        let inline_buf = super::bound(&list, inline_gpu, (0, 16, 1), None).unwrap();
        list.note_inline_clamp();
        super::done(&list, &inline_buf);
        list.close();
        host.execute(&[&list]);

        let mut p = std::ptr::null_mut();
        // SAFETY: mapped shared buffers, list has run.
        unsafe {
            hoisted_buf.Map(0, None, Some(&mut p)).unwrap();
            let base = p.cast::<u8>().add(hoisted_off as usize).cast::<u32>();
            assert_eq!(base.add(0).read_volatile(), 1 << 24, "hoisted record 0 fits");
            assert_eq!(base.add(4).read_volatile(), 1 << 24, "hoisted record 1 fits");
            hoisted_buf.Unmap(0, None);

            inline_buf.Map(0, None, Some(&mut p)).unwrap();
            assert_eq!(
                p.cast::<u32>().read_volatile(),
                0,
                "inline suffix sees budget spent by hoisted prelude"
            );
            inline_buf.Unmap(0, None);
        }
        assert_eq!(host.log_messages(), None);
    }
}
