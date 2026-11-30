//! Views without a resource object found without the view table's lock
//! (`VICTORY_VIEW_LOCAL`).
//!
//! Every table entry a draw or dispatch mirrors looks its view up in the
//! view table ([`super::view_at`]), under the table's read lock, which every
//! title thread binding or writing views takes and every new view's writer
//! excludes (binds split, boot sp-1: 8 of a dispatch bind's 83 us, 13 of a
//! draw's 112, about 0.4 us a lookup).
//!
//! An entry of a view without a resource object (a constant buffer, placed
//! memory, a sampler) never changes once it is made: [`super::forget`] frees
//! only entries of views of resource objects, and an entry freed is made
//! again under a new generation. So `(index, generation)` names one such
//! view for the whole run, and a copy of it kept anywhere stays current, with
//! nothing to pin. This keeps copies in a table of [`SLOTS`] entries by
//! index, read with no lock and no write: a sequence word per entry (odd
//! while it is written) checked before and after its words are read.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering, fence};

use super::View;

/// Entries of the table (by view index: the newest views, which are the
/// ones made in a row, keep their own).
const SLOTS: usize = 1 << 16;

/// Words of a view's copy: its kind, then its fields.
const WORDS: usize = 32;

#[derive(Default)]
struct Entry {
    seq: AtomicU32,
    key: AtomicU64,
    words: [AtomicU32; WORDS],
}

static TABLE: OnceLock<Box<[Entry]>> = OnceLock::new();

/// Whether lookups take views without a resource object from the table
/// (`VICTORY_VIEW_LOCAL`: `1`, or `abK` with the draw cost profile's A/B
/// schedule; off by default).
pub(super) fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = FOR_TESTS.with(std::cell::Cell::get) {
        return on;
    }
    static ON: OnceLock<crate::drawcost::Experiment> = OnceLock::new();
    ON.get_or_init(|| crate::drawcost::Experiment::parse(std::env::var("VICTORY_VIEW_LOCAL").ok().as_deref(), false))
        .on()
}

#[cfg(test)]
thread_local! {
    /// [`on`] for the tests of one thread.
    pub(super) static FOR_TESTS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

fn key(index: u32, generation: u32) -> u64 {
    // Generations start at 1: no key is 0, the key of an entry never written.
    u64::from(generation) << 32 | u64::from(index)
}

/// A view's copy in words; none for a view of a resource object.
fn encode(view: &View) -> Option<[u32; WORDS]> {
    let mut w = [0u32; WORDS];
    match view {
        &View::Constant(address, size) => {
            w[0] = 1;
            w[1] = address as u32;
            w[2] = (address >> 32) as u32;
            w[3] = size;
        }
        View::Sampler(words) => {
            w[0] = 2;
            w[1..14].copy_from_slice(words);
        }
        View::ConsoleSampler(words) => {
            w[0] = 3;
            w[1..28].copy_from_slice(words);
        }
        View::Placed(unordered, resource, desc) => {
            w[0] = 4 | u32::from(*unordered) << 8;
            w[1..15].copy_from_slice(resource);
            w[15..31].copy_from_slice(desc);
        }
        View::Shader(..) | View::Unordered(..) => return None,
    }
    Some(w)
}

fn decode(w: &[u32; WORDS]) -> Option<View> {
    Some(match w[0] & 0xff {
        1 => View::Constant(u64::from(w[1]) | u64::from(w[2]) << 32, w[3]),
        2 => View::Sampler(w[1..14].try_into().ok()?),
        3 => View::ConsoleSampler(w[1..28].try_into().ok()?),
        4 => View::Placed(w[0] >> 8 & 1 != 0, w[1..15].try_into().ok()?, w[15..31].try_into().ok()?),
        _ => return None,
    })
}

/// The view of entry `index` at `generation`, if the table holds it.
pub(super) fn get(index: u32, generation: u32) -> Option<View> {
    let entry = &TABLE.get()?[index as usize % SLOTS];
    let before = entry.seq.load(Ordering::Acquire);
    if before & 1 != 0 || entry.key.load(Ordering::Relaxed) != key(index, generation) {
        return None;
    }
    let mut w = [0u32; WORDS];
    for (word, at) in w.iter_mut().zip(&entry.words) {
        *word = at.load(Ordering::Relaxed);
    }
    // The words were read before the sequence is read again: a write that
    // began meanwhile moved it.
    fence(Ordering::Acquire);
    if entry.seq.load(Ordering::Relaxed) != before {
        return None;
    }
    decode(&w)
}

/// Keeps `view`, entry `index` at `generation`, if it is a view without a
/// resource object (another thread writing the same entry: not kept).
pub(super) fn put(index: u32, generation: u32, view: &View) {
    let Some(w) = encode(view) else {
        return;
    };
    let table = TABLE.get_or_init(|| (0..SLOTS).map(|_| Entry::default()).collect());
    let entry = &table[index as usize % SLOTS];
    let seq = entry.seq.load(Ordering::Relaxed);
    // Acquire the last writer's even sequence so its key and words precede
    // this writer's stores in each atomic's modification order.
    if seq & 1 != 0
        || entry
            .seq
            .compare_exchange(seq, seq.wrapping_add(1), Ordering::Acquire, Ordering::Relaxed)
            .is_err()
    {
        return;
    }
    // The odd sequence before any word: a reader seeing a word of this
    // write sees the sequence moved.
    fence(Ordering::Release);
    entry.key.store(key(index, generation), Ordering::Relaxed);
    for (at, word) in entry.words.iter().zip(w) {
        at.store(word, Ordering::Relaxed);
    }
    entry.seq.store(seq.wrapping_add(2), Ordering::Release);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn placed(n: u32) -> View {
        let resource: [u32; 14] = std::array::from_fn(|i| n.wrapping_mul(31).wrapping_add(i as u32));
        let desc: [u32; 16] = std::array::from_fn(|i| n ^ (i as u32) << 20);
        View::Placed(n % 2 == 1, resource, desc)
    }

    /// Every kind of view without a resource object comes back as it went
    /// in; views of resource objects are not kept.
    #[test]
    fn views_without_a_resource_come_back_word_for_word() {
        let views = [
            View::Constant(0x1234_5678_9abc_def0, 4096),
            View::Sampler(std::array::from_fn(|i| i as u32 * 3 + 1)),
            View::ConsoleSampler(std::array::from_fn(|i| 0xdead_0000 | i as u32)),
            placed(7),
            placed(8),
        ];
        for (n, view) in views.iter().enumerate() {
            let index = 1_000_000 + n as u32;
            put(index, 3, view);
            assert_eq!(get(index, 3).as_ref(), Some(view));
            assert_eq!(get(index, 4), None, "another generation is another view");
            assert_eq!(get(index + SLOTS as u32, 3), None, "another index in the same entry");
        }
        let shader = View::Shader(0x5000, None);
        put(2_000_000, 1, &shader);
        assert_eq!(get(2_000_000, 1), None);
        assert_eq!(encode(&View::Unordered(1, 0, None)), None);
    }

    /// A newer view in the same entry takes it; the older is not found.
    #[test]
    fn an_entry_holds_the_last_view_put() {
        let (a, b) = (3_000_000u32, 3_000_000 + SLOTS as u32);
        put(a, 1, &placed(1));
        put(b, 1, &placed(2));
        assert_eq!(get(a, 1), None);
        assert_eq!(get(b, 1), Some(placed(2)));
    }

    /// Readers racing writers of the same entries find either nothing or the
    /// very view of the key they ask for, never another view's words.
    #[test]
    fn racing_readers_see_whole_views_or_none() {
        let base = 4_000_000u32;
        // Four entries, each shared by two indices the writers alternate.
        let index = move |n: u32| base + (n % 4) + (n / 4 % 2) * SLOTS as u32;
        for n in 0..8 {
            put(index(n), 1, &placed(index(n)));
        }
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let writers: Vec<_> = (0..2)
            .map(|t| {
                let stop = stop.clone();
                std::thread::spawn(move || {
                    let mut n = t;
                    while !stop.load(Ordering::Relaxed) {
                        put(index(n), 1, &placed(index(n)));
                        n = n.wrapping_add(3);
                        std::thread::yield_now();
                    }
                })
            })
            .collect();
        let (mut found, mut asked) = (0u32, 0u32);
        let started = std::time::Instant::now();
        while found < 2_000 && started.elapsed() < std::time::Duration::from_secs(5) {
            let i = index(asked);
            if let Some(view) = get(i, 1) {
                assert_eq!(view, placed(i), "index {i}");
                found += 1;
            }
            asked = asked.wrapping_add(1);
        }
        stop.store(true, Ordering::Relaxed);
        writers.into_iter().for_each(|w| w.join().unwrap());
        assert!(found > 0, "the readers found none in {asked} lookups");
    }
}
