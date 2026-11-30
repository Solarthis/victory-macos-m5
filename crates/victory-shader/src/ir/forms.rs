//! The program rewritten so that more of it is code every lane runs, which a
//! console wave64 program run as two 32-lane host waves needs wherever its
//! halves must meet (`emit::wave32`): without the console's branches that
//! only skip code no lane is left for. The console takes such a branch when no
//! lane of the wave is in EXEC; here every lane walks the code with EXEC
//! clear instead, where vector instructions and memory accesses do nothing.
//!
//! Ported from TaynanGT/Vice-Tay `0ef44bc` (`ir.rs`, from fxceless's
//! victory-fork). Changed: that tree moves spilled SGPRs into registers of
//! their own first, here lane writes stay as they are, so a branch over a
//! `v_writelane_b32` whose register is read afterwards is kept (the write
//! ignores EXEC), and the spill reads structurisation resolves
//! (`structure::Structured::restored`) count as the copies they are. A branch
//! over a change of the floating-point mode or a scalar write to memory is
//! kept too.

use std::collections::{HashMap, HashSet};
use std::hash::BuildHasher;

use super::{Block, Exit, Inst, Phi, Program, Reg, Value, link, rename, split_irreducible};
use crate::gfx10::Fields;

/// The program without its early-outs: an `s_cbranch_execz` to a block that
/// only ends the program (`if (!inBounds) return;`, the outermost branch of
/// most compute programs) is left out, so the lanes that would have left walk
/// the body with EXEC clear. Vector instructions and every effect are masked
/// by EXEC already, as on the console, where the branch is taken only when no
/// lane of the wave is left; scalar code has no effects. A program too long
/// for the branch to reach its end has the other form of the same early-out:
/// `s_cbranch_execnz` over a far jump to that end, which is left out as
/// well. `None` if the program has no such branch.
pub(crate) fn without_early_outs(p: &Program) -> Option<Program> {
    let mut blocks = p.blocks.clone();
    let mut any = false;
    for (b, block) in blocks.iter_mut().enumerate() {
        if let Some(next) = early_out_continuation(p, b) {
            block.insts.pop();
            block.exit = Exit::Jump(next);
            any = true;
        }
    }
    if !any {
        return None;
    }
    rebuild(blocks, p.wave64)
}

/// The linked, renamed program of `blocks` (their exits changed), without the
/// blocks nothing reaches any more.
fn rebuild(blocks: Vec<Block>, wave64: bool) -> Option<Program> {
    let mut seen = vec![false; blocks.len()];
    let mut stack = vec![0];
    while let Some(b) = stack.pop() {
        if !std::mem::replace(&mut seen[b], true) {
            stack.extend(blocks[b].exit.successors());
        }
    }
    let mut index = vec![usize::MAX; blocks.len()];
    for (next, (b, _)) in seen.iter().enumerate().filter(|(_, s)| **s).enumerate() {
        index[b] = next;
    }
    let mut kept: Vec<Block> = blocks
        .into_iter()
        .zip(&seen)
        .filter_map(|(block, &s)| s.then_some(block))
        .collect();
    for block in &mut kept {
        block.phis.clear();
        match &mut block.exit {
            Exit::Jump(t) => *t = index[*t],
            Exit::Branch { taken, not_taken } => {
                *taken = index[*taken];
                *not_taken = index[*not_taken];
            }
            Exit::End | Exit::Indirect => {}
        }
    }
    link(&mut kept);
    if !kept[0].preds.is_empty() {
        return None;
    }
    split_irreducible(&mut kept).ok()?;
    Some(rename(kept, wave64))
}

/// Whether block `b` only ends the program.
fn ends_program(p: &Program, b: usize) -> bool {
    p.blocks[b].exit == Exit::End
        && p.blocks[b]
            .insts
            .iter()
            .all(|i| matches!(i.fields, Fields::Sopp { .. }))
}

/// Whether block `b` is the far jump of a console branch whose target is too
/// far for the branch's 16-bit offset (`s_getpc_b64`, an address added to it,
/// `s_setpc_b64`) to a block that only ends the program. Code that does any
/// work on the way stays what it is.
fn far_jump_to_end(p: &Program, b: usize) -> bool {
    let block = &p.blocks[b];
    matches!(block.exit, Exit::Jump(target) if ends_program(p, target))
        && block.insts.iter().all(|i| {
            matches!(
                i.name(),
                "s_getpc_b64" | "s_add_u32" | "s_addc_u32" | "s_setpc_b64"
            )
        })
}

/// Where the lanes that stay go when block `b` ends in an early-out:
/// `s_cbranch_execz` to a block that only ends the program, or
/// `s_cbranch_execnz` whose other way is a far jump to such a block. The
/// branch is then left out and the code goes on there.
fn early_out_continuation(p: &Program, b: usize) -> Option<usize> {
    let Exit::Branch { taken, not_taken } = p.blocks[b].exit else {
        return None;
    };
    match p.blocks[b].insts.last()?.name() {
        "s_cbranch_execz" if ends_program(p, taken) => Some(not_taken),
        "s_cbranch_execnz" if far_jump_to_end(p, not_taken) => Some(taken),
        _ => None,
    }
}

/// Code whose effect does not stop with EXEC clear, so a branch over it is
/// kept: a change of the floating-point mode, a scalar write to memory.
fn not_skippable(inst: &Inst) -> bool {
    let name = inst.name();
    name.starts_with("s_setreg")
        || matches!(name, "s_round_mode" | "s_denorm_mode")
        || name.starts_with("s_store")
        || name.starts_with("s_buffer_store")
        || name.contains("scratch_store")
        || name.starts_with("s_atomic")
        || name.starts_with("s_buffer_atomic")
}

/// As [`without_early_outs`], and also without the branches that only skip a
/// region when no lane is left for it: an `s_cbranch_execz` whose target is
/// where the skipped code ends up anyway (`if (c) { ... }` with nothing else
/// leaving the region). Every lane then walks the region with EXEC clear for
/// those that would have skipped it, and LDS accesses and exchanges inside it
/// are in code every lane runs.
/// The console takes such a branch only when no lane of the wave is left, and
/// then its scalar code does not run: a branch is kept if the code after it
/// could see that (a scalar register or SCC that the region changes and the
/// join merges with the value from before; EXEC aside, which is empty either
/// way; a VGPR the region writes by lane, which ignores EXEC). `None` if
/// nothing changes.
///
/// With `deep`, looks closer at what the code after the branch can see. A
/// scalar the region moves away and back (or parks in a VGPR lane and reads
/// back, `restored`: those reads' values by the value they copy) is the value
/// it copies, and so is a scalar phi whose arguments all come to one value;
/// a join nothing reads shows no one the difference; and the join may have
/// other ways in (an inner branch that ends together with an outer one).
pub(crate) fn without_skips<S: BuildHasher>(
    p: &Program,
    deep: bool,
    restored: &HashMap<Value, Value, S>,
) -> Option<Program> {
    let n = p.blocks.len();
    // Scalars moved from register to register are the value they copy.
    let mut copy: HashMap<Value, Value> = restored.iter().map(|(&r, &s)| (r, s)).collect();
    // Values something reads, directly or through joins. A scalar operation
    // none of whose results is read reads nothing either.
    let mut live: HashSet<Value> = HashSet::new();
    let idle = |inst: &Inst, live: &HashSet<Value>| {
        let name = inst.name();
        matches!(inst.fields, Fields::Sop { .. })
            && !(name.starts_with("s_setpc")
                || name.starts_with("s_swappc")
                || name.starts_with("s_call")
                || name.starts_with("s_rfe")
                || name.starts_with("s_movrel")
                || name.starts_with("s_subvector"))
            && inst.writes.iter().all(|w| !live.contains(&w.1))
    };
    for block in &p.blocks {
        for inst in &block.insts {
            if matches!(inst.name(), "s_mov_b32" | "s_mov_b64")
                && inst.reads.len() == inst.writes.len()
                && inst
                    .reads
                    .iter()
                    .chain(&inst.writes)
                    .all(|r| matches!(r.0, Reg::S(_)))
            {
                copy.extend(
                    inst.writes
                        .iter()
                        .zip(&inst.reads)
                        .map(|(w, r)| (w.1, r.1)),
                );
            }
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for block in &p.blocks {
            for inst in &block.insts {
                if !idle(inst, &live) {
                    for r in &inst.reads {
                        changed |= live.insert(r.1);
                    }
                }
            }
            for phi in &block.phis {
                if live.contains(&phi.value) {
                    for &a in &phi.args {
                        changed |= live.insert(a);
                    }
                }
            }
        }
    }
    if deep {
        copy_through_phis(p, &mut copy);
    }
    let root = |v: Value| if deep { follow(&copy, v) } else { v };
    // Whether the region a skip of `b` to `target` leaves out is a pure skip.
    let skipped = |b: usize, target: usize, first: usize| -> bool {
        let mut inside = vec![false; n];
        let mut stack = vec![first];
        while let Some(x) = stack.pop() {
            if x == target || inside[x] {
                continue;
            }
            if x == b {
                return false; // a loop back to the branch
            }
            inside[x] = true;
            match p.blocks[x].exit {
                Exit::End | Exit::Indirect => return false,
                exit => stack.extend(exit.successors()),
            }
        }
        // Entered only through the branch.
        for x in (0..n).filter(|&x| inside[x]) {
            if p.blocks[x].preds.iter().any(|&q| q != b && !inside[q]) {
                return false;
            }
        }
        // VGPRs written by lane in the region, and code that ignores EXEC.
        let mut by_lane: HashSet<Reg> = HashSet::new();
        for x in (0..n).filter(|&x| inside[x]) {
            for inst in &p.blocks[x].insts {
                if not_skippable(inst) {
                    return false;
                }
                if inst.name() == "v_writelane_b32" {
                    by_lane.extend(inst.writes.iter().map(|w| w.0));
                }
            }
        }
        // The join sees no scalar the region changed, nor a lane write.
        let join = &p.blocks[target];
        for phi in &join.phis {
            let watched = match phi.reg {
                Reg::S(c) => c != super::EXEC && c != super::EXEC + 1,
                Reg::Scc => true,
                Reg::V(_) => by_lane.contains(&phi.reg),
            };
            // (a join nothing reads shows no one the difference)
            if !watched || deep && !live.contains(&phi.value) {
                continue;
            }
            if matches!(phi.reg, Reg::V(_)) {
                return false;
            }
            let before: Vec<Value> = join
                .preds
                .iter()
                .zip(&phi.args)
                .filter(|(q, _)| **q == b)
                .map(|(_, a)| root(*a))
                .collect();
            let mut within = join
                .preds
                .iter()
                .zip(&phi.args)
                .filter(|(q, _)| inside[**q])
                .map(|(_, a)| root(*a));
            if within.any(|a| !before.contains(&a)) {
                return false;
            }
        }
        // Other ways into the join than the branch and the region change
        // nothing in that: the lanes that would have skipped arrive from the
        // region instead, with the same scalars.
        deep || !join.preds.iter().any(|&q| q != b && !inside[q])
    };
    let mut blocks = p.blocks.clone();
    let mut any = false;
    for (b, block) in blocks.iter_mut().enumerate() {
        let Exit::Branch { taken, not_taken } = p.blocks[b].exit else {
            continue;
        };
        let next = early_out_continuation(p, b).or_else(|| {
            let skip = p.blocks[b]
                .insts
                .last()
                .is_some_and(|i| i.name() == "s_cbranch_execz");
            (skip && skipped(b, taken, not_taken)).then_some(not_taken)
        });
        if let Some(next) = next {
            block.insts.pop();
            block.exit = Exit::Jump(next);
            any = true;
        }
    }
    if !any {
        return None;
    }
    rebuild(blocks, p.wave64)
}

/// The value `v` is a copy of, followed to the end of `copy`'s chains (a
/// cycle, which loop phis can make, ends where it closes).
fn follow(copy: &HashMap<Value, Value>, mut v: Value) -> Value {
    for _ in 0..=copy.len() {
        match copy.get(&v) {
            Some(&c) if c != v => v = c,
            _ => break,
        }
    }
    v
}

/// The one value every argument of the scalar `phi` comes to (the phi's own
/// value left aside, as a loop's back edge brings it), if there is one.
fn single_source(copy: &HashMap<Value, Value>, phi: &Phi) -> Option<Value> {
    let mut one = None;
    for x in phi
        .args
        .iter()
        .map(|&a| follow(copy, a))
        .filter(|&x| x != phi.value)
    {
        if *one.get_or_insert(x) != x {
            return None;
        }
    }
    one
}

/// Adds to `copy` the scalar phis that pass one value through (a join of
/// branches none of which changed it): such a phi is a copy of that value. A
/// phi that merges a real change is not. Repeats until no phi is added, for a
/// phi may pass through the ones before it.
fn copy_through_phis(p: &Program, copy: &mut HashMap<Value, Value>) {
    let mut added = true;
    while added {
        added = false;
        for phi in p.blocks.iter().flat_map(|b| &b.phis) {
            if copy.contains_key(&phi.value) || !matches!(phi.reg, Reg::S(_) | Reg::Scc) {
                continue;
            }
            if let Some(one) = single_source(copy, phi) {
                copy.insert(phi.value, one);
                added = true;
            }
        }
    }
}
