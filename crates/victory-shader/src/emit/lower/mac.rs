//! Settings of the lighting/Mac ports (`emit::Options`), all off by default,
//! grouped in a struct so adding a switch needs no new field in existing test
//! initializers and minimal edits to `lower.rs`.
//!
//! Descriptor dwords read as data ([`Mac::descriptor_as_data`],
//! `emit::Options::descriptor_as_data`; from ScarlettMac 4921b7e6 by way of
//! halfwave50 e6b84a0): a program that reads a descriptor's dwords as
//! numbers, never as a resource, had its translation stopped where the
//! descriptor's source could not answer a dword ([`Lower::view_addresses`]'
//! dwords of a slot, [`Lower::descriptor_data`]). With this setting the two
//! ends that can answer them do:
//!
//! * a buffer's dword 2, its record count (bytes for a raw view), is filled
//!   into the host's view-address table by the host itself, from the view
//!   the slot holds (`descriptor/host.rs`, `address_words`), and the program
//!   reads it from the same table as dwords 0-1;
//! * a scalar load through a root descriptor's address reads the resource
//!   itself, the memory the load names (`emit`, "Root parameters past the
//!   user SGPRs": a root descriptor is a title address), through the title
//!   memory page table, as a scalar load from memory is; the program's
//!   root views are then title memory too (`root_memory`).
//!
//! What stays refused is what the host cannot answer from the view: a
//! buffer's dword 3 (its console format words) and an image's dwords 4-7
//! (its depth, base level and sample count), so a program that reads one is
//! still stopped instead of computing with a made-up value. The title's
//! `ShallowWaterSim:CS_MinTimestepReduce` (`ceb5eb68cd99cb07`) is the one
//! program it is for.

use super::*;

/// Optional lowering settings; all `false` (default) preserves the baseline
/// translation bit-for-bit.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Mac {
    /// A size query on a writable image (`getDimensions`) asks for level 0
    /// instead of an undefined level (`emit::Options::uav_size_level0`).
    /// D3DMetal answers an undefined level with 0 x 0 and level 0 with the
    /// size of the view's level (`uav_size_tests`), fixing blocky sun-shadow
    /// edges in `cascadeshadows_processing:CS_ComputeMinMax`
    /// (`07f451a14b13fecb`).
    pub uav_level0: bool,
    /// `emit::Options::halves_walk`: skips around cross-half hand-overs are
    /// walked (`emit::walk`), and a first-lane read that only one thread of
    /// the group can reach (`Lower::first_alone`) returns that thread's own
    /// value.
    pub walk: bool,
    /// `emit::Options::halves_local`: cross-half reads where no group barrier
    /// can go are answered from the reader's own 32-lane half instead of
    /// refusing the program (also used internally during `emit::walk`'s probe
    /// pass).
    pub halves_local: bool,
    /// `emit::Options::halves_shared_lds`: allow 33..=64-thread wave64
    /// programs whose unsynced LDS cannot receive split-wave barriers to
    /// translate anyway (approximate; off by default).
    pub halves_shared_lds: bool,
    /// A descriptor's dwords that the program only reads as numbers come
    /// from the descriptor's own source rather than stopping the program
    /// (`emit::Options::descriptor_as_data`, [`Lower::view_addresses`],
    /// [`Lower::memory_smem`]; the module notes, "Descriptor dwords read as
    /// data").
    pub descriptor_as_data: bool,
}

impl Mac {
    /// With [`Mac::descriptor_as_data`]: whether root parameter `param` is a
    /// root descriptor, whose address a scalar load reads as the resource's
    /// own memory (the module notes, "Descriptor dwords read as data"); the
    /// program's root views are then title memory (`root_memory`).
    pub(super) fn root_as_memory(&self, layout: &[crate::native::RootParam], param: usize) -> bool {
        self.descriptor_as_data && matches!(layout.get(param).map(|p| p.root), Some(RootType::Descriptor))
    }

    /// How many leading dwords of a buffer descriptor the host's view
    /// addresses answer ([`Lower::view_addresses`]): the address (0-1), and
    /// with [`Mac::descriptor_as_data`] the record count (2), which the host
    /// fills in too (`descriptor/host.rs`, `address_words`).
    pub(super) fn buffer_words(&self) -> u32 {
        if self.descriptor_as_data { 3 } else { 2 }
    }
}

thread_local! {
    /// Size queries on writable images in the translations this thread
    /// made since [`take_uav_size_queries`]: from a descriptor's dwords,
    /// by `image_get_resinfo`.
    static UAV_SIZE_QUERIES: std::cell::Cell<[u32; 2]> = const { std::cell::Cell::new([0; 2]) };
    /// Blocks where lowering wanted a cross-half hand-over but the block was
    /// not run in step by the whole group (`exchanges_wanted`).
    static EXCHANGES_WANTED: std::cell::RefCell<Option<Vec<usize>>> = const { std::cell::RefCell::new(None) };
}

/// Records an IR block where a cross-half hand-over could not be placed
/// because not every lane of the group ran it in step.
pub(super) fn note_exchange_wanted(block: usize) {
    EXCHANGES_WANTED.with(|w| {
        if let Some(list) = w.borrow_mut().as_mut() {
            list.push(block);
        }
    });
}

/// Runs `f`, returning its result and the IR blocks where lowering wanted a
/// cross-half hand-over outside `in_step`.
pub(crate) fn exchanges_wanted<T>(f: impl FnOnce() -> T) -> (T, Vec<usize>) {
    EXCHANGES_WANTED.with(|w| *w.borrow_mut() = Some(Vec::new()));
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            EXCHANGES_WANTED.with(|w| *w.borrow_mut() = None);
        }
    }
    let _reset = Reset;
    let out = f();
    let wanted = EXCHANGES_WANTED.with(|w| w.borrow_mut().take().unwrap_or_default());
    (out, wanted)
}

/// Counts a size query on a writable image whose answer the program
/// uses, whatever [`Mac::uav_level0`] says.
pub(super) fn note_uav_size_query(resinfo: bool) {
    UAV_SIZE_QUERIES.with(|q| {
        let mut n = q.get();
        n[usize::from(resinfo)] += 1;
        q.set(n);
    });
}

/// Whether `p` reads one of `values` as a number: in an instruction that
/// does not take it as part of a descriptor (an image's or a buffer's
/// resource, a sampler, the base of a scalar buffer load), directly or
/// through phis.
pub(super) fn read_as_numbers(p: &Program, values: &[Value]) -> bool {
    let mut set: HashSet<Value> = values.iter().copied().collect();
    loop {
        let before = set.len();
        for phi in p.blocks.iter().flat_map(|b| &b.phis) {
            if phi.args.iter().any(|a| set.contains(a)) {
                set.insert(phi.value);
            }
        }
        if set.len() == before {
            break;
        }
    }
    let within = |o: &Operand, reg: Reg| match (*o, reg) {
        (Operand::Scalar { code, dwords }, Reg::S(r)) => (code..code + dwords).contains(&r),
        _ => false,
    };
    p.blocks.iter().flat_map(|b| &b.insts).any(|i| {
        i.reads.iter().any(|&(reg, v)| {
            set.contains(&v)
                && !match &i.fields {
                    Fields::Image { rsrc, sampler, .. } => {
                        within(rsrc, reg) || sampler.as_ref().is_some_and(|s| within(s, reg))
                    }
                    Fields::Buffer { rsrc, .. } => within(rsrc, reg),
                    Fields::Smem { base, .. } => within(base, reg),
                    _ => false,
                }
        })
    })
}

/// The counts since the last call, and zeroes them: queries from a
/// descriptor's dwords, queries by `image_get_resinfo`.
#[cfg(test)]
pub(crate) fn take_uav_size_queries() -> [u32; 2] {
    UAV_SIZE_QUERIES.with(|q| q.replace([0; 2]))
}
