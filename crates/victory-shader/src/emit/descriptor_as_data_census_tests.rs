//! What `VICTORY_DESCRIPTOR_AS_DATA` changes in a title's own programs:
//! every container under `VICTORY_DAD_CENSUS` (a folder, its subfolders too:
//! a shader cache's `shader-containers`), translated as a run under D3DMetal
//! does, once without [`Options::descriptor_as_data`] and once with it. A
//! program counts as changed when one side refuses it and the other does
//! not, or when both translate it and the DXIL, the title-memory binding
//! or the root views differ. The shader cache keys on the setting for every
//! program (`victory_gpu::shader_cache`, bit 15 of the build index), so a
//! run with it translates the whole title again: this says how much of that
//! is a new translation. Skipped without the variable (the containers are
//! the title's and stay outside the repository). `VICTORY_DAD_CENSUS_MAX`
//! takes only that many (in name order), `VICTORY_DAD_CENSUS_THREADS` (8)
//! translate them.

use std::path::PathBuf;

use super::{HostShader, Options, Wave32, translate_with_rung};

/// The options a run under D3DMetal translates with (as the guard sink
/// census has them), lockstep and no wave32 ladder.
fn host_options(descriptor_as_data: bool) -> Options {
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
        descriptor_as_data,
        ..Default::default()
    }
}

/// What of a translation the comparison looks at.
#[derive(PartialEq, Eq)]
struct Made {
    dxil: Vec<u8>,
    memory: bool,
    roots: (Vec<u8>, Vec<u8>, Vec<u8>),
}

impl Made {
    fn of(s: &HostShader) -> Self {
        Made { dxil: s.dxil.clone(), memory: s.memory, roots: (s.root_cbvs.clone(), s.root_srvs.clone(), s.root_uavs.clone()) }
    }
}

/// One program's outcome without and with the setting (`Err`: refused, why).
type Outcome = (String, Result<Made, String>, Result<Made, String>);

#[test]
fn descriptor_as_data_census() {
    let Some(dir) = std::env::var_os("VICTORY_DAD_CENSUS") else {
        eprintln!("VICTORY_DAD_CENSUS is not set; skipped");
        return;
    };
    let number = |name: &str| std::env::var(name).ok().and_then(|v| v.parse::<usize>().ok());
    let most = number("VICTORY_DAD_CENSUS_MAX").unwrap_or(usize::MAX);
    let threads = number("VICTORY_DAD_CENSUS_THREADS").unwrap_or(8).max(1);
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
    let outcomes: Vec<Outcome> = std::thread::scope(|s| {
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                s.spawn(|| {
                    let mut mine = Vec::new();
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(file) = files.get(i) else { break };
                        let container = std::fs::read(file).expect("a container");
                        let name = file.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
                        let side = |on: bool| {
                            let (made, _) = translate_with_rung(&container, host_options(on));
                            made.as_ref().map(Made::of).map_err(|e| e.to_string())
                        };
                        mine.push((name, side(false), side(true)));
                    }
                    mine
                })
            })
            .collect();
        workers.into_iter().flat_map(|w| w.join().expect("a census worker")).collect()
    });
    let mut now_translated = Vec::new();
    let mut now_refused = Vec::new();
    let mut changed = Vec::new();
    let (mut same, mut both_refused, mut memory) = (0usize, 0usize, 0usize);
    for (name, off, on) in &outcomes {
        match (off, on) {
            (Err(why), Ok(_)) => now_translated.push((name, why.clone())),
            (Ok(_), Err(why)) => now_refused.push((name, why.clone())),
            (Err(_), Err(_)) => both_refused += 1,
            (Ok(a), Ok(b)) if a == b => same += 1,
            (Ok(a), Ok(b)) => {
                memory += usize::from(a.memory != b.memory);
                changed.push(name);
            }
        }
    }
    println!(
        "descriptor-as-data census: {} containers in {:.1} s on {threads} threads; translated alike {same}, \
         changed {} ({memory} of them now bind title memory or stop), translated now {} (refused without), \
         refused now {} (translated without), refused both ways {both_refused}",
        outcomes.len(),
        started.elapsed().as_secs_f64(),
        changed.len(),
        now_translated.len(),
        now_refused.len(),
    );
    for (name, why) in &now_translated {
        println!("  translated now: {name} (without: {why})");
    }
    for (name, why) in now_refused.iter().take(20) {
        println!("  refused now: {name} ({why})");
    }
    changed.sort();
    for name in changed.iter().take(30) {
        println!("  changed: {name}");
    }
    assert!(now_refused.is_empty(), "the setting must not refuse what translated without it");
}
