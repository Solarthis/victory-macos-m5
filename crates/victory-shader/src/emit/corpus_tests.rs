//! Every compute container of a folder of a title's own shaders, translated as
//! a run on a 32-lane host does, then validated (`VICTORY_DXIL`, a
//! `dxil.dll`) and made into a pipeline on each hardware adapter. Skipped
//! without `VICTORY_SHADER_CORPUS`: the containers are the title's and stay
//! outside the repository. `VICTORY_NO_GPU=1` leaves the pipelines out.

use super::host::Host;
use super::validator::Validator;
use super::{Options, Wave32, translate_with_rung};

/// `VICTORY_WAVE32` as the host reads it (`exact`, or `all`/`1`): the
/// ladder instead of lockstep.
pub(super) fn wave32_from_env() -> Wave32 {
    match std::env::var("VICTORY_WAVE32").as_deref() {
        Ok("exact") => Wave32::Exact,
        Ok("all" | "1") => Wave32::All,
        _ => Wave32::Off,
    }
}

/// The options a run under D3DMetal translates with, but for write marks and
/// atomic locks, which bind buffers of their own.
pub(super) fn host_options() -> Options {
    let wave32 = wave32_from_env();
    Options {
        view_marks: true,
        atomic_locks: true,
        atomic_lock_rounds: true,
        bias_as_gradients: true,
        host_wave32: true,
        narrow_waves: true,
        rt_miss: false,
        lockstep: wave32 == Wave32::Off,
        wave32,
        ..Default::default()
    }
}

#[test]
fn corpus_translations_validate_and_make_pipelines() {
    let Some(dir) = std::env::var_os("VICTORY_SHADER_CORPUS") else {
        eprintln!("VICTORY_SHADER_CORPUS is not set; skipped");
        return;
    };
    let mut validator = std::env::var_os("VICTORY_DXIL")
        .map(|p| Validator::load(Some(std::path::Path::new(&p))).expect("the validator loads"));
    // `VICTORY_NO_GPU=1`: translate and validate only.
    let hosts = if std::env::var_os("VICTORY_NO_GPU").is_some() {
        Vec::new()
    } else {
        Host::each_hardware()
    };
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .expect("the corpus folder")
        .map(|e| e.expect("an entry").path())
        .collect();
    files.sort();
    let (mut made, mut refused, mut wrong) = (0, 0, Vec::new());
    for file in files {
        let name = file
            .file_stem()
            .expect("a name")
            .to_string_lossy()
            .into_owned();
        let container = std::fs::read(&file).expect("a container");
        let (made_as, rung) = translate_with_rung(&container, host_options());
        let mut shader = match made_as {
            Ok(s) => s,
            Err(e) => {
                refused += 1;
                println!("{name}\trefused\t{e}");
                continue;
            }
        };
        let rung = rung.map_or_else(String::new, |r| format!("\t{r}"));
        if let Some(v) = validator.as_mut()
            && let Err(e) = v.validate(&mut shader.dxil)
        {
            let lines: Vec<&str> = e.lines().take(6).collect();
            wrong.push(format!("{name}: invalid: {}", lines.join(" | ")));
            println!("{name}\tinvalid{rung}");
            continue;
        }
        let mut failed = false;
        for (adapter, host) in &hosts {
            if let Err(e) = host.compute_pipeline(&shader) {
                wrong.push(format!("{name}: {adapter}: {e}"));
                failed = true;
            }
        }
        made += usize::from(!failed);
        println!(
            "{name}\t{}{rung}",
            if failed { "no pipeline" } else { "pipeline" }
        );
    }
    println!(
        "{made} pipelines on {} adapters, {refused} refused, {} wrong",
        hosts.len(),
        wrong.len()
    );
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
