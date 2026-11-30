//! SCC of a lane-mask operation read as data.
//!
//! A mask operation sets SCC to "some lane of the result is set": one scalar
//! for the whole console wave. A branch on it goes the lane's own way
//! ([`Lanes::scc_lane`]); anything else that reads it (`s_cselect`,
//! `s_addc`, a join with another SCC) needs the wave's value.

use super::{Key, Map, Set};
use crate::ir::{EXEC, Exit, Program, Reg, Value};

/// Where the wave's value of a lane-mask operation's SCC comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SccData {
    /// Whether any lane of the result (its mask dwords) is set: a ballot
    /// where the operation is.
    Any { low: Value, high: Option<Value> },
    /// Read only past a loop the operation's own branch leaves: the value
    /// the console wave leaves it with (a lane that leaves early would still
    /// see others looping).
    Left(bool),
    /// Read past a loop lanes leave one by one, where the console wave's
    /// last value is not known.
    AfterLoop,
}

/// [`SccData`] of every SCC in `masks` (a mask operation's, with the result
/// it tests) that something reads as data.
pub(super) fn classify(
    p: &Program,
    masks: &Map<Value, Key>,
    lockstep: bool,
) -> Map<Value, SccData> {
    let mut out = Map::default();
    if masks.is_empty() {
        return out;
    }
    // Blocks reading each SCC value, and the joins taking it. A branch on a
    // mask operation's own SCC reads no data.
    let mut reads: Map<Value, Vec<usize>> = Map::default();
    let mut joins: Map<Value, Vec<(Value, usize)>> = Map::default();
    for (b, block) in p.blocks.iter().enumerate() {
        for phi in block.phis.iter().filter(|phi| phi.reg == Reg::Scc) {
            for &a in &phi.args {
                joins.entry(a).or_default().push((phi.value, b));
            }
        }
        for inst in &block.insts {
            if let Some(v) = inst.read(Reg::Scc)
                && !(inst.name().starts_with("s_cbranch_scc") && masks.contains_key(&v))
            {
                reads.entry(v).or_default().push(b);
            }
        }
    }
    for (&scc, &(low, high)) in masks {
        // The blocks the value reaches a data read in, through joins.
        let mut at = Vec::new();
        let mut joined = Vec::new();
        let mut seen = Set::default();
        let mut work = vec![scc];
        while let Some(v) = work.pop() {
            at.extend(reads.get(&v).into_iter().flatten());
            for &(phi, b) in joins.get(&v).into_iter().flatten() {
                if seen.insert(phi) {
                    joined.push(b);
                    work.push(phi);
                }
            }
        }
        if at.is_empty() {
            continue;
        }
        at.extend(joined);
        let Some((def, inst)) = p.blocks.iter().enumerate().find_map(|(b, block)| {
            let writes = |i: &&crate::ir::Inst| i.writes.iter().any(|w| w.1 == scc);
            Some((b, block.insts.iter().find(writes)?))
        }) else {
            continue;
        };
        // Past a loop: another pass through `def` can go by without the
        // reader, so a lane may reach it while others still loop.
        // In lockstep no lane leaves a loop before its wave.
        let past = |&r: &usize| {
            !lockstep && r != def && reaches(p, p.blocks[def].exit.successors(), def, r)
        };
        let data = if !at.iter().any(past) {
            SccData::Any {
                low,
                high: (high != low).then_some(high),
            }
        } else if let Some(set) = left_with(p, def, inst, scc, &at) {
            SccData::Left(set)
        } else {
            SccData::AfterLoop
        };
        out.insert(scc, data);
    }
    out
}

/// Whether a path from `from` gets to `to` without entering `avoid`.
fn reaches(p: &Program, from: Vec<usize>, to: usize, avoid: usize) -> bool {
    let mut seen = Set::default();
    let mut work = from;
    while let Some(b) = work.pop() {
        if b == avoid || !seen.insert(b) {
            continue;
        }
        if b == to {
            return true;
        }
        work.extend(p.blocks[b].exit.successors());
    }
    false
}

/// The value of `scc` (written by `inst` in block `def`) in a wave that
/// reaches the blocks `at`, if `def`'s closing branch tests it (or the EXEC
/// written with it) and only one way out of that branch leads to them.
fn left_with(
    p: &Program,
    def: usize,
    inst: &crate::ir::Inst,
    scc: Value,
    at: &[usize],
) -> Option<bool> {
    let Exit::Branch { taken, not_taken } = p.blocks[def].exit else {
        return None;
    };
    let branch = p.blocks[def].insts.last()?;
    let exec = inst.write(Reg::S(EXEC));
    // Whether the branch is taken when the result has a lane set.
    let when_set = match branch.name() {
        "s_cbranch_scc1" if branch.read(Reg::Scc) == Some(scc) => true,
        "s_cbranch_scc0" if branch.read(Reg::Scc) == Some(scc) => false,
        "s_cbranch_execnz" if exec.is_some() && branch.read(Reg::S(EXEC)) == exec => true,
        "s_cbranch_execz" if exec.is_some() && branch.read(Reg::S(EXEC)) == exec => false,
        _ => return None,
    };
    // A reader the other way never reaches without passing `def` again.
    let only = |other: usize| {
        at.iter()
            .all(|&r| r != def && !reaches(p, vec![other], r, def))
    };
    match (only(not_taken), only(taken)) {
        (true, false) => Some(when_set),
        (false, true) => Some(!when_set),
        _ => None,
    }
}
