//! What `VICTORY_GUARD_SINK` takes out of a title's own programs: every
//! container under `VICTORY_SINK_CENSUS` (a folder, its subfolders too: a
//! shader cache's `shader-containers`), translated as a run under D3DMetal
//! does with the sink on; the live instructions and live selects of each
//! module before and after it ([`super::SINK_COUNTS`]). Skipped without the
//! variable: the containers are the title's and stay outside the repository.
//! `VICTORY_SINK_CENSUS_MAX` takes only that many (in name order),
//! `VICTORY_SINK_CENSUS_THREADS` (8) translate them.

use std::path::PathBuf;

use super::{GUARD_SINK_FOR_TESTS, Options, SINK_COUNTS, Wave32, translate_with_rung};

/// The options a run under D3DMetal translates with (`corpus_tests`'s, which
/// builds on Windows only), lockstep and no wave32 ladder.
fn host_options() -> Options {
    Options {
        view_marks: true,
        atomic_locks: true,
        atomic_lock_rounds: true,
        bias_as_gradients: true,
        host_wave32: true,
        narrow_waves: true,
        rt_miss: false,
        lockstep: true,
        wave32: Wave32::Off,
        ..Default::default()
    }
}

/// One program's outcome: selects taken out, live selects before, live
/// instructions before, its name; `None` if it was refused.
type Outcome = Option<(u64, u64, u64, String)>;

#[test]
fn guard_sink_census() {
    let Some(dir) = std::env::var_os("VICTORY_SINK_CENSUS") else {
        eprintln!("VICTORY_SINK_CENSUS is not set; skipped");
        return;
    };
    let number = |name: &str| std::env::var(name).ok().and_then(|v| v.parse::<usize>().ok());
    let most = number("VICTORY_SINK_CENSUS_MAX").unwrap_or(usize::MAX);
    let threads = number("VICTORY_SINK_CENSUS_THREADS").unwrap_or(8).max(1);
    let mut files = Vec::new();
    let mut folders = vec![PathBuf::from(dir)];
    while let Some(folder) = folders.pop() {
        for entry in std::fs::read_dir(&folder).expect("a folder").flatten() {
            let path = entry.path();
            if path.is_dir() {
                folders.push(path);
            } else if path.extension().is_some_and(|e| e == "bin") {
                files.push(path);
            }
        }
    }
    files.sort();
    files.truncate(most);
    let started = std::time::Instant::now();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let (outcomes, counts): (Vec<Vec<Outcome>>, Vec<[u64; 6]>) = std::thread::scope(|s| {
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                s.spawn(|| {
                    GUARD_SINK_FOR_TESTS.with(|on| on.set(Some(true)));
                    let mut mine = Vec::new();
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(file) = files.get(i) else { break };
                        let container = std::fs::read(file).expect("a container");
                        let before = SINK_COUNTS.with(std::cell::Cell::get);
                        let (made_as, _) = translate_with_rung(&container, host_options());
                        let after = SINK_COUNTS.with(std::cell::Cell::get);
                        let d = |k: usize| after[k] - before[k];
                        let name = file.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
                        mine.push(made_as.is_ok().then(|| (d(4).saturating_sub(d(5)), d(4), d(2), name)));
                    }
                    (mine, SINK_COUNTS.with(std::cell::Cell::get))
                })
            })
            .collect();
        workers.into_iter().map(|w| w.join().expect("a census worker")).unzip()
    });
    let mut n = [0u64; 6];
    for c in &counts {
        for (k, v) in c.iter().enumerate() {
            n[k] += v;
        }
    }
    let mut each: Vec<(u64, u64, u64, String)> = outcomes.into_iter().flatten().flatten().collect();
    let refused = files.len() - each.len();
    let pct = |a: u64, b: u64| if a == 0 { 0.0 } else { 100.0 * (a as f64 - b as f64) / a as f64 };
    println!(
        "guard sink census: {} programs translated ({refused} refused) of {} containers in {:.1} s on {threads} threads; \
         {} modules sunk, {} changed; live instructions {} -> {} (-{:.2} %), live selects {} -> {} (-{:.2} %)",
        each.len(),
        files.len(),
        started.elapsed().as_secs_f64(),
        n[0],
        n[1],
        n[2],
        n[3],
        pct(n[2], n[3]),
        n[4],
        n[5],
        pct(n[4], n[5]),
    );
    each.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
    for (removed, selects, insts, name) in each.iter().take(15) {
        println!("  {name}: {removed} of {selects} live selects taken out ({insts} live instructions before)");
    }
    let changed = each.iter().filter(|e| e.0 > 0).count();
    println!("  programs with fewer live selects: {changed} of {}", each.len());
}
