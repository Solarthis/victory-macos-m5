//! A lane-mask operation's SCC read as data ([`SccData`]).

use super::super::bitcode::{Bin, pred};
use super::{LANE_MASK, Lower, MaskData, Val, Why};
use crate::ir::Value;
use crate::structure::SccData;

const AFTER_LOOP: Why = "a lane mask's SCC read as data past a loop lanes leave one by one";

impl Lower<'_> {
    /// The console wave's SCC `scc`, as data: constant past a loop the wave
    /// leaves one way, else whether any lane of the result is set, from the
    /// ballots taken where the result is written.
    pub(super) fn mask_scc(&mut self, scc: Value, data: SccData) -> Result<Val, Why> {
        let (low, high) = match data {
            SccData::Left(set) => return Ok(Val::Bit(self.s.m.bool(set))),
            SccData::AfterLoop => return Err(AFTER_LOOP),
            SccData::Any { low, high } => (low, high),
        };
        // Any other stage's host wave is not the console's.
        if self.mask_data != MaskData::Console {
            return Err(LANE_MASK);
        }
        let mut any = self.mask_dword(low)?;
        let high = high.map(|h| self.mask_dword(h)).transpose()?;
        // Beside the ballots, so every use the operation reaches sees it.
        let at = match self.def_block.get(&scc) {
            Some(&b) if b != self.cur_ir => {
                self.tail[b].ok_or("a lane mask written after its use")?
            }
            _ => self.cur,
        };
        if let Some(high) = high {
            any = self.s.m.bin(at, Bin::Or, any, high);
        }
        let zero = self.s.m.i32(0);
        Ok(Val::Bit(self.s.m.cmp(at, pred::NE, any, zero)))
    }
}
