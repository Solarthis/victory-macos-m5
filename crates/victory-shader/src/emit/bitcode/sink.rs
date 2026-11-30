//! One guard select for a run of guarded writes (`VICTORY_GUARD_SINK=1`,
//! [`super::super::guard_sink`]; off by default). Ported from ScarlettPort's
//! `bitcode::opt::GUARDS` pass (`Module::sink_guards`, engine 0.5.x; on by
//! default there since 0.5.0).
//!
//! A block whose EXEC the console narrows without a branch has every vector
//! write lowered as `select(g, new, old)` (`Lower::write_placed`). A run of
//! such writes (the int8 networks' `v_dot4` chains: thousands of selects in
//! one program, one per dot product) then costs a select per instruction,
//! and each instruction reads the select before it. Two rules, both exact:
//!
//! - a select on `g` whose arm is itself a select on `g` takes that select's
//!   own arm on the same side (`select(g, x, select(g, a, b))` is
//!   `select(g, x, b)`);
//! - an instruction without an effect whose result is only ever seen in
//!   lanes where `g` holds (it reaches nothing but the taken arm of selects
//!   on `g`, through other such instructions) reads `a` where it read
//!   `select(g, a, b)`: the same value in every lane that can see the
//!   result.
//!
//! A run of writes under one guard then keeps one select at its end; the
//! rest are read by nothing, and [`Module::write`] leaves them out (it
//! writes live instructions only, and the shader flags follow what it
//! writes: [`Module::uses`]). Reads of memory, wave operations and
//! divisions are not rewritten: another address or divisor in a lane nobody
//! looks at is still a read or a division there, and a wave operation reads
//! the other lanes.

use super::{Attr, Bin, Func, Module, Op, Term, V, for_each_operand, successors};

/// What a call does besides returning its result (ScarlettPort's
/// `opt::Effect`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Effect {
    /// Nothing, and the result depends on the arguments alone for the whole
    /// run of the shader (arithmetic, handles, inputs, constant buffers,
    /// resource sizes).
    Pure,
    /// Nothing, but the result depends on memory a store may change
    /// (buffer and texture reads).
    Reads,
    /// Nothing, but the result depends on which lanes run the instruction
    /// (wave and quad operations).
    Lanes,
    /// Stores, atomics, barriers, outputs, discards.
    Writes,
}

fn effect(f: &Func) -> Effect {
    let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
    match f.attr {
        Some(Attr::ReadNone) => Effect::Pure,
        // A shader cannot write a constant buffer or resize a resource.
        Some(Attr::ReadOnly) if name.starts_with("cbufferLoadLegacy") || name.starts_with("getDimensions") => {
            Effect::Pure
        }
        Some(Attr::ReadOnly) if name.starts_with("wave") => Effect::Lanes,
        Some(Attr::ReadOnly) => Effect::Reads,
        // Declared with the attribute of calls that have effects, and have
        // none: they read the other lanes' values.
        _ if name.starts_with("wave") || name.starts_with("quad") => Effect::Lanes,
        _ => Effect::Writes,
    }
}

/// Replaces every value `op` reads by `f` of it.
fn map_operands(op: &mut Op, mut f: impl FnMut(V) -> V) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            *a = f(*a);
            *b = f(*b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => *v = f(*v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            *a = f(*a);
            *b = f(*b);
            *c = f(*c);
        }
        Op::Call(_, args) => args.iter_mut().for_each(|a| *a = f(*a)),
        Op::Phi(inc) => inc.iter_mut().for_each(|x| x.0 = f(x.0)),
        Op::Gep(_, p, idx) => {
            *p = f(*p);
            idx.iter_mut().for_each(|i| *i = f(*i));
        }
    }
}

impl Module {
    /// The blocks reached from the entry, each after the blocks that
    /// dominate it (reverse postorder, as [`Module::write`] lays them out).
    fn reverse_postorder(&self) -> Vec<usize> {
        let n = self.blocks.len();
        let succs = |b: usize| successors(self.blocks[b].term);
        let mut seen = vec![false; n];
        let mut post = Vec::new();
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match succs(b).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        post
    }

    /// The pass (module docs). Returns the instructions it rewrote.
    pub(crate) fn sink_guards(&mut self) -> usize {
        #[derive(Clone, Copy, PartialEq)]
        enum Only {
            /// No use seen yet.
            Top,
            /// Seen only where this condition holds.
            Under(V),
            /// Seen elsewhere too.
            Any,
        }
        let meet = |a: Only, b: Only| match (a, b) {
            (Only::Top, x) | (x, Only::Top) => x,
            (Only::Under(x), Only::Under(y)) if x == y => Only::Under(x),
            _ => Only::Any,
        };
        if self.blocks.is_empty() {
            return 0;
        }
        let effects: Vec<Effect> = self.funcs.iter().map(effect).collect();
        let order = self.reverse_postorder();
        let n = self.insts.len();
        let rewritable = |m: &Module, i: u32| match &m.insts[i as usize].op {
            Op::Bin(op, ..) => !matches!(op, Bin::UDiv | Bin::SDiv | Bin::URem),
            Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) => true,
            Op::Call(f, _) => effects[*f as usize] == Effect::Pure,
            _ => false,
        };
        let mut only = vec![Only::Top; n];
        // Users after the values they read: blocks in reverse dominator
        // order, each from its end.
        for &b in order.iter().rev() {
            if let Some(Term::CondBr(V::Inst(c), ..)) = self.blocks[b].term {
                only[c as usize] = Only::Any;
            }
            let blk = &self.blocks[b];
            for &k in blk.body.iter().rev().chain(blk.phis.iter()) {
                // (`Top`: unread, dead code passes nothing on.)
                let mine = if rewritable(self, k) { only[k as usize] } else { Only::Any };
                let op = &self.insts[k as usize].op;
                let mut seen = |v: V, how: Only| {
                    if let V::Inst(j) = v {
                        only[j as usize] = meet(only[j as usize], how);
                    }
                };
                match op {
                    Op::Select(c, t, f) => {
                        seen(*c, Only::Any);
                        // The taken arm is seen where `c` holds (and no more
                        // than where the select is seen).
                        seen(*t, if t == f { mine } else { Only::Under(*c) });
                        seen(*f, mine);
                    }
                    Op::Phi(_) => for_each_operand(op, |v| seen(v, Only::Any)),
                    _ => for_each_operand(op, |v| seen(v, mine)),
                }
            }
        }
        let arm = |m: &Module, v: V, g: V, taken: bool| -> V {
            let mut v = v;
            for _ in 0..64 {
                match v {
                    V::Inst(s) => match &m.insts[s as usize].op {
                        Op::Select(c, a, b) if *c == g => v = if taken { *a } else { *b },
                        _ => break,
                    },
                    _ => break,
                }
            }
            v
        };
        let mut rewrote = 0;
        for &b in &order {
            for idx in 0..self.blocks[b].body.len() {
                let k = self.blocks[b].body[idx];
                let mut op = self.insts[k as usize].op.clone();
                if let Op::Select(c, t, f) = &mut op {
                    let g = *c;
                    *t = arm(self, *t, g, true);
                    *f = arm(self, *f, g, false);
                }
                if let Only::Under(g) = only[k as usize]
                    && rewritable(self, k)
                {
                    map_operands(&mut op, |v| if v == g { v } else { arm(self, v, g, true) });
                }
                if !same_operands(&op, &self.insts[k as usize].op) {
                    rewrote += 1;
                }
                self.insts[k as usize].op = op;
            }
        }
        rewrote
    }
}

#[cfg(test)]
impl Module {
    /// The instructions [`Module::write`] writes ([`Module::live`]), and the
    /// selects among them.
    pub(crate) fn live_counts(&self) -> (u64, u64) {
        let live = self.live();
        let mut n = (0, 0);
        for b in &self.blocks {
            for &i in b.phis.iter().chain(&b.body).filter(|&&i| live[i as usize]) {
                n.0 += 1;
                n.1 += u64::from(matches!(self.insts[i as usize].op, Op::Select(..)));
            }
        }
        n
    }
}

/// Whether two forms of one instruction read the same values.
fn same_operands(a: &Op, b: &Op) -> bool {
    let (mut x, mut y) = (Vec::new(), Vec::new());
    for_each_operand(a, |v| x.push(v));
    for_each_operand(b, |v| y.push(v));
    x == y
}

#[cfg(test)]
mod tests {
    use super::super::{Cast, Const, Ty, TypeDef, pred};
    use super::*;

    impl Module {
        fn int_bits(&self, t: Ty) -> Option<u32> {
            match self.types[t.0 as usize] {
                TypeDef::Int(bits) => Some(bits),
                _ => None,
            }
        }
    }

    fn mask(bits: u32) -> u64 {
        if bits >= 64 { !0 } else { (1 << bits) - 1 }
    }

    /// `x` of `bits` bits as a signed number.
    fn signed(bits: u32, x: u64) -> i64 {
        if bits < 64 && x >> (bits - 1) & 1 != 0 { (x | !mask(bits)) as i64 } else { x as i64 }
    }

    /// `main` with one block and a function of each kind of effect.
    struct Kit {
        m: Module,
        b: usize,
        pure: V,
        reads: V,
        writes: V,
    }

    fn kit() -> Kit {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let pure = m.function("dx.op.binary.i32", fty, Some(Attr::ReadNone), false);
        let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        Kit { m, b, pure, reads, writes }
    }

    /// Selects the writer keeps: those [`Module::live`] marks.
    fn live_selects(m: &Module) -> usize {
        let live = m.live();
        m.blocks
            .iter()
            .flat_map(|b| b.body.iter())
            .filter(|&&i| live[i as usize] && matches!(m.insts[i as usize].op, Op::Select(..)))
            .count()
    }

    #[test]
    fn a_run_of_guarded_writes_keeps_one_select() {
        let Kit { mut m, b, pure, reads, writes } = kit();
        let i32t = m.int(32);
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        let input = m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
        let (zero, one, two) = (m.i32(0), m.i32(1), m.i32(2));
        let lane = m.call(b, input, vec![zero, zero]);
        let g = m.cmp(b, pred::IULT, lane, two);
        // r = old; four times: r = g ? f(r) : r; then stored.
        let old = m.call(b, reads, vec![two, two]);
        let mut r = old;
        for _ in 0..4 {
            let x = m.call(b, pure, vec![r, one]);
            r = m.select(b, g, x, r);
        }
        // A read under the same guard keeps its select'd address.
        let seen = m.call(b, reads, vec![r, one]);
        let y = m.select(b, g, seen, old);
        m.call(b, writes, vec![r, y]);
        m.terminate(b, Term::Ret);
        // (the first input is the lane's: the guard holds for 0 and not for 3)
        let inputs: [&[u32]; 2] = [&[0, 1, 2, 3, 5], &[3, 1, 2, 7, 5]];
        let before: Vec<_> = inputs.iter().map(|i| run(&m, i)).collect();
        assert_eq!(live_selects(&m), 5);
        assert!(m.sink_guards() > 0);
        let after: Vec<_> = inputs.iter().map(|i| run(&m, i)).collect();
        assert_eq!(after, before);
        assert_eq!(live_selects(&m), 2, "the last write's and the read's");
        m.write();
    }

    /// A wave operation under the guard reads the other lanes: its operand
    /// keeps its select, and so does what reaches it.
    #[test]
    fn wave_operations_and_divisions_keep_their_selects() {
        let Kit { mut m, b, pure, reads, writes } = kit();
        let i32t = m.int(32);
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        let first = m.function("dx.op.waveReadLaneFirst.i32", fty, Some(Attr::NoUnwind), false);
        let input = m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
        let (zero, one, two) = (m.i32(0), m.i32(1), m.i32(2));
        let lane = m.call(b, input, vec![zero, zero]);
        let g = m.cmp(b, pred::IULT, lane, two);
        let old = m.call(b, reads, vec![two, two]);
        let x = m.call(b, pure, vec![old, one]);
        let r = m.select(b, g, x, old);
        let w = m.call(b, first, vec![r, one]);
        let r2 = m.select(b, g, w, r);
        let d = m.bin(b, Bin::UDiv, one, r2);
        let r3 = m.select(b, g, d, r2);
        m.call(b, writes, vec![one, r3]);
        m.terminate(b, Term::Ret);
        let inputs: [&[u32]; 3] = [&[0, 1, 2, 3, 5], &[3, 1, 2, 7, 5], &[1, 0, 0, 0, 0]];
        let values: Vec<_> = inputs.iter().map(|i| run(&m, i)).collect();
        let before = live_selects(&m);
        m.sink_guards();
        assert_eq!(live_selects(&m), before, "nothing to sink past");
        assert_eq!(inputs.iter().map(|i| run(&m, i)).collect::<Vec<_>>(), values);
        m.write();
    }

    /// Runs `main` of a module the generator made for one lane, with
    /// `inputs` as what its inputs read: the stores it makes, in order.
    fn run(m: &Module, inputs: &[u32]) -> Vec<(String, Vec<u64>)> {
        let mut vals: Vec<Option<u64>> = vec![None; m.insts.len()];
        let mut memory = [0u64; 16];
        let mut trace = Vec::new();
        let eval = |vals: &[Option<u64>], v: V| -> u64 {
            match v {
                V::Inst(i) => vals[i as usize].expect("a value defined before its use"),
                V::Const(c) => match (&m.consts[c as usize].1, m.int_bits(m.consts[c as usize].0)) {
                    (Const::Int(x), Some(bits)) => *x as u64 & mask(bits),
                    (Const::Float(bits), _) => u64::from(*bits),
                    _ => 0,
                },
                _ => panic!("a global or function as a value"),
            }
        };
        let (mut b, mut from) = (0usize, usize::MAX);
        for _ in 0..4000 {
            let blk = &m.blocks[b];
            // Joins take their values together, before any is assigned.
            let joined: Vec<(u32, u64)> = blk
                .phis
                .iter()
                .map(|&p| {
                    let Op::Phi(incoming) = &m.insts[p as usize].op else { panic!("a join") };
                    let v = incoming.iter().find(|x| x.1 == from).expect("a value for the edge taken");
                    (p, eval(&vals, v.0))
                })
                .collect();
            for (p, x) in joined {
                vals[p as usize] = Some(x);
            }
            for &i in &blk.body {
                let inst = &m.insts[i as usize];
                let bits = m.int_bits(inst.ty);
                let float = |x: u64| f32::from_bits(x as u32);
                let r = match &inst.op {
                    Op::Bin(op, x, y) => {
                        let (x, y) = (eval(&vals, *x), eval(&vals, *y));
                        match bits {
                            Some(bits) => {
                                let r = match op {
                                    Bin::Add => x.wrapping_add(y),
                                    Bin::Sub => x.wrapping_sub(y),
                                    Bin::Mul => x.wrapping_mul(y),
                                    Bin::And => x & y,
                                    Bin::Or => x | y,
                                    Bin::Xor => x ^ y,
                                    Bin::Shl => x << y,
                                    Bin::LShr => x >> y,
                                    Bin::AShr => (signed(bits, x) >> y) as u64,
                                    Bin::UDiv => x.checked_div(y).unwrap_or(0),
                                    _ => panic!("no other divisions here"),
                                };
                                r & mask(bits)
                            }
                            None => {
                                let (x, y) = (float(x), float(y));
                                let r = match op {
                                    Bin::Add => x + y,
                                    Bin::Sub => x - y,
                                    _ => x * y,
                                };
                                u64::from(r.to_bits())
                            }
                        }
                    }
                    Op::Cmp(p, x, y) => {
                        let wide = m.int_bits(m.type_of(*x));
                        let (x, y) = (eval(&vals, *x), eval(&vals, *y));
                        let holds = match wide {
                            Some(bits) => {
                                let (sx, sy) = (signed(bits, x), signed(bits, y));
                                match *p {
                                    pred::EQ => x == y,
                                    pred::NE => x != y,
                                    pred::IUGT => x > y,
                                    pred::IUGE => x >= y,
                                    pred::IULT => x < y,
                                    pred::IULE => x <= y,
                                    pred::SGT => sx > sy,
                                    pred::SGE => sx >= sy,
                                    pred::SLT => sx < sy,
                                    _ => sx <= sy,
                                }
                            }
                            None => {
                                let (x, y) = (float(x), float(y));
                                if x.is_nan() || y.is_nan() {
                                    p & 8 != 0
                                } else {
                                    (p & 1 != 0 && x == y) || (p & 2 != 0 && x > y) || (p & 4 != 0 && x < y)
                                }
                            }
                        };
                        u64::from(holds)
                    }
                    Op::Select(c, t, f) => {
                        if eval(&vals, *c) != 0 {
                            eval(&vals, *t)
                        } else {
                            eval(&vals, *f)
                        }
                    }
                    Op::Cast(op, x) => {
                        let from_bits = m.int_bits(m.type_of(*x));
                        let x = eval(&vals, *x);
                        match (op, from_bits, bits) {
                            (Cast::Bitcast, _, _) => x,
                            (Cast::ZExt, _, _) => x,
                            (Cast::SExt, Some(f), Some(t)) => signed(f, x) as u64 & mask(t),
                            (Cast::Trunc, _, Some(t)) => x & mask(t),
                            _ => panic!("a cast the generator does not make"),
                        }
                    }
                    Op::Call(f, args) => {
                        let a: Vec<u64> = args.iter().map(|&v| eval(&vals, v)).collect();
                        let name = m.funcs[*f as usize].name.as_str();
                        match name {
                            "dx.op.loadInput.i32" => u64::from(inputs[(a[0] ^ a[1]) as usize % inputs.len()]),
                            "dx.op.binary.i32" => a[0].min(a[1]),
                            "dx.op.cbufferLoadLegacy.i32" => {
                                u64::from(inputs[a[0] as usize % inputs.len()].rotate_left(a[1] as u32 & 31))
                            }
                            "dx.op.bufferLoad.i32" => memory[(a[0] ^ a[1]) as usize % 16],
                            "dx.op.waveReadLaneFirst.i32" => a[0] ^ a[1],
                            _ => {
                                memory[a[0] as usize % 16] = a[1];
                                trace.push((name.to_owned(), a));
                                0
                            }
                        }
                    }
                    _ => panic!("an instruction the generator does not make"),
                };
                vals[i as usize] = Some(r);
            }
            from = b;
            b = match blk.term.expect("a terminator") {
                Term::Ret => {
                    trace.push(("ret".into(), Vec::new()));
                    return trace;
                }
                Term::Br(t) => t,
                Term::CondBr(c, t, f) => {
                    if eval(&vals, c) != 0 {
                        t
                    } else {
                        f
                    }
                }
            };
        }
        trace.push(("still running".into(), Vec::new()));
        trace
    }

    /// A random structured program over a few registers, as the lowering
    /// makes them: every register joined at every join, guarded writes,
    /// conditions tested again behind their branch (ScarlettPort's
    /// generator for its clean-up passes).
    struct Gen {
        k: Kit,
        rng: u64,
        regs: Vec<V>,
        conds: Vec<V>,
        cur: usize,
        input: V,
        table: V,
        wave: V,
        /// The operands of the block's last read (to read the place again,
        /// and to store to it).
        last: Option<(V, V)>,
    }

    impl Gen {
        fn next(&mut self, n: u64) -> u64 {
            self.rng ^= self.rng << 13;
            self.rng ^= self.rng >> 7;
            self.rng ^= self.rng << 17;
            (self.rng >> 11) % n
        }

        fn reg(&mut self) -> V {
            let n = self.next(self.regs.len() as u64) as usize;
            self.regs[n]
        }

        /// A register or a small constant.
        fn value(&mut self) -> V {
            match self.next(4) {
                0 => {
                    let k = [0u32, 1, 2, 31, u32::MAX, 0x8000_0000, 7][self.next(7) as usize];
                    self.k.m.i32(k)
                }
                _ => self.reg(),
            }
        }

        fn cond(&mut self) -> V {
            let c = self.cur;
            let made = match self.next(6) {
                0 if !self.conds.is_empty() => {
                    let n = self.next(self.conds.len() as u64) as usize;
                    return self.conds[n];
                }
                1 if self.conds.len() > 1 => {
                    let (a, b) = (self.next(self.conds.len() as u64), self.next(self.conds.len() as u64));
                    let op = [Bin::And, Bin::Or, Bin::Xor][self.next(3) as usize];
                    self.k.m.bin(c, op, self.conds[a as usize], self.conds[b as usize])
                }
                2 if !self.conds.is_empty() => {
                    let n = self.next(self.conds.len() as u64) as usize;
                    let t = self.k.m.bool(true);
                    self.k.m.bin(c, Bin::Xor, self.conds[n], t)
                }
                _ => {
                    let p = pred::EQ + self.next(10) as u8;
                    let (x, y) = (self.reg(), self.value());
                    self.k.m.cmp(c, p, x, y)
                }
            };
            self.conds.push(made);
            made
        }

        fn statement(&mut self) {
            let c = self.cur;
            let d = self.next(self.regs.len() as u64) as usize;
            let i32t = self.k.m.int(32);
            let f32t = self.k.m.float();
            let r = match self.next(16) {
                0..=3 => {
                    let op = [Bin::Add, Bin::Sub, Bin::Mul, Bin::And, Bin::Or, Bin::Xor][self.next(6) as usize];
                    let (x, y) = (self.value(), self.value());
                    self.k.m.bin(c, op, x, y)
                }
                4 => {
                    let op = [Bin::Shl, Bin::LShr, Bin::AShr][self.next(3) as usize];
                    let x = self.value();
                    let by = self.next(32) as u32;
                    let by = self.k.m.i32(by);
                    self.k.m.bin(c, op, x, by)
                }
                5 | 6 | 14 | 15 => {
                    // A guarded write: the old value where the guard fails,
                    // often under the guard of the write before (a run).
                    let last = self.conds.last().copied();
                    let g = match last {
                        Some(g) if self.next(2) == 0 => g,
                        _ => self.cond(),
                    };
                    let x = if self.next(2) == 0 {
                        let (a, b) = (self.reg(), self.value());
                        self.k.m.call(c, self.k.pure, vec![a, b])
                    } else {
                        self.value()
                    };
                    self.k.m.select(self.cur, g, x, self.regs[d])
                }
                7 => {
                    let (x, y) = (self.value(), self.value());
                    let f = [self.k.pure, self.input, self.table, self.wave][self.next(4) as usize];
                    self.k.m.call(c, f, vec![x, y])
                }
                8 | 9 => {
                    let again = self.next(2) == 0;
                    let (x, y) = match self.last {
                        Some(last) if again => last,
                        _ => (self.value(), self.value()),
                    };
                    self.last = Some((x, y));
                    self.k.m.call(c, self.k.reads, vec![x, y])
                }
                10 => {
                    // A store, half the time to the place read last.
                    let (mut x, y) = (self.value(), self.value());
                    let there = self.next(2) == 0;
                    if let Some((a, b)) = self.last
                        && there
                    {
                        x = self.k.m.bin(c, Bin::Xor, a, b);
                    }
                    self.k.m.call(c, self.k.writes, vec![x, y]);
                    return;
                }
                11 => {
                    // Float arithmetic, read back as bits.
                    let (x, y) = (self.value(), self.value());
                    let (x, y) = (self.k.m.cast(c, Cast::Bitcast, x, f32t), self.k.m.cast(c, Cast::Bitcast, y, f32t));
                    let op = [Bin::Add, Bin::Sub, Bin::Mul][self.next(3) as usize];
                    let f = self.k.m.bin(c, op, x, y);
                    if self.next(2) == 0 {
                        let p = self.next(16) as u8;
                        let t = self.k.m.cmp(c, p, f, y);
                        self.conds.push(t);
                    }
                    self.k.m.cast(c, Cast::Bitcast, f, i32t)
                }
                12 => {
                    let g = self.cond();
                    self.k.m.cast(self.cur, Cast::ZExt, g, i32t)
                }
                _ => {
                    let x = self.value();
                    let f = self.k.m.cast(c, Cast::Bitcast, x, f32t);
                    self.k.m.cast(c, Cast::Bitcast, f, i32t)
                }
            };
            self.regs[d] = r;
        }

        fn code(&mut self, depth: u32) {
            for _ in 0..1 + self.next(6) {
                match self.next(8) {
                    0 | 1 if depth > 0 => self.branch(depth - 1),
                    2 if depth > 0 => self.repeat(depth - 1),
                    _ => self.statement(),
                }
            }
        }

        /// if / else, every register joined.
        fn branch(&mut self, depth: u32) {
            let c = self.cond();
            let i32t = self.k.m.int(32);
            let (then, other, join) = (self.k.m.new_block(), self.k.m.new_block(), self.k.m.new_block());
            self.k.m.terminate(self.cur, Term::CondBr(c, then, other));
            let (before, known) = (self.regs.clone(), self.conds.len());
            self.cur = then;
            self.last = None;
            self.code(depth);
            let (then_regs, then_end) = (std::mem::replace(&mut self.regs, before), self.cur);
            self.k.m.terminate(then_end, Term::Br(join));
            self.conds.truncate(known);
            self.cur = other;
            self.last = None;
            if self.next(3) != 0 {
                self.code(depth);
            }
            let other_end = self.cur;
            self.k.m.terminate(other_end, Term::Br(join));
            self.conds.truncate(known);
            for (r, &t) in then_regs.iter().enumerate() {
                let p = self.k.m.phi(join, i32t);
                self.k.m.set_phi(p, vec![(t, then_end), (self.regs[r], other_end)]);
                self.regs[r] = p;
            }
            self.cur = join;
            self.last = None;
        }

        /// A loop that runs at most a few times, every register joined at
        /// its head.
        fn repeat(&mut self, depth: u32) {
            let i32t = self.k.m.int(32);
            let (head, exit) = (self.k.m.new_block(), self.k.m.new_block());
            let before = self.cur;
            self.k.m.terminate(before, Term::Br(head));
            let entering = self.regs.clone();
            let joins: Vec<V> = (0..self.regs.len()).map(|_| self.k.m.phi(head, i32t)).collect();
            let count = self.k.m.phi(head, i32t);
            self.regs = joins.clone();
            let known = self.conds.len();
            self.cur = head;
            self.last = None;
            self.code(depth);
            let one = self.k.m.i32(1);
            let next = self.k.m.bin(self.cur, Bin::Add, count, one);
            let limit = 1 + self.next(3) as u32;
            let limit = self.k.m.i32(limit);
            let mut more = self.k.m.cmp(self.cur, pred::IULT, next, limit);
            if self.next(2) == 0 {
                let c = self.cond();
                more = self.k.m.bin(self.cur, Bin::And, more, c);
            }
            let latch = self.cur;
            self.k.m.terminate(latch, Term::CondBr(more, head, exit));
            for (r, &p) in joins.iter().enumerate() {
                self.k.m.set_phi(p, vec![(entering[r], before), (self.regs[r], latch)]);
            }
            let zero = self.k.m.i32(0);
            self.k.m.set_phi(count, vec![(zero, before), (next, latch)]);
            self.conds.truncate(known);
            self.cur = exit;
            self.last = None;
        }
    }

    fn random_program(seed: u64) -> Module {
        let mut k = kit();
        let i32t = k.m.int(32);
        let fty = k.m.func_ty(i32t, vec![i32t, i32t]);
        let input = k.m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
        let table = k.m.function("dx.op.cbufferLoadLegacy.i32", fty, Some(Attr::ReadOnly), false);
        let wave = k.m.function("dx.op.waveReadLaneFirst.i32", fty, Some(Attr::NoUnwind), false);
        let b = k.b;
        let mut g = Gen {
            k,
            rng: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
            regs: Vec::new(),
            conds: Vec::new(),
            cur: b,
            input,
            table,
            wave,
            last: None,
        };
        for r in 0..5 {
            let (x, y) = (g.k.m.i32(r), g.k.m.i32(r * 3));
            let v = g.k.m.call(b, input, vec![x, y]);
            g.regs.push(v);
        }
        g.code(3);
        g.code(2);
        // Every register is read at the end.
        for r in 0..g.regs.len() {
            let at = g.k.m.i32(r as u32);
            g.k.m.call(g.cur, g.k.writes, vec![at, g.regs[r]]);
        }
        g.k.m.terminate(g.cur, Term::Ret);
        g.k.m
    }

    /// Random programs store the same with their guards sunk, for inputs
    /// where guards hold and where they do not; and the pass finds selects
    /// to take out.
    #[test]
    fn random_programs_store_the_same_with_guards_sunk() {
        let (mut rewrote, mut fewer) = (0, 0);
        for seed in 1..=600u64 {
            let mut m = random_program(seed);
            let inputs: Vec<Vec<u32>> = (0..6u32)
                .map(|n| {
                    (0..7u32)
                        .map(|i| match n {
                            0 => 0,
                            1 => i,
                            2 => u32::MAX - i,
                            _ => (seed as u32 ^ n).wrapping_mul(0x9E37_79B9).rotate_left(i * 5) ^ (i << 28),
                        })
                        .collect()
                })
                .collect();
            let expected: Vec<_> = inputs.iter().map(|i| run(&m, i)).collect();
            let selects = live_selects(&m);
            rewrote += m.sink_guards();
            for (i, want) in inputs.iter().zip(&expected) {
                assert_eq!(&run(&m, i), want, "seed {seed}");
            }
            let left = live_selects(&m);
            assert!(left <= selects, "seed {seed}: {left} selects live, {selects} before");
            fewer += selects - left;
            m.write();
        }
        eprintln!("random programs: {rewrote} instructions rewritten, {fewer} selects fewer");
        assert!(rewrote > 0 && fewer > 0, "{rewrote} rewritten, {fewer} selects fewer");
    }
}
