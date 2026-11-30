//! D3DMetal's verdict on mesh pipelines. D3D12 reports success for a mesh
//! pipeline over Metal's output limit: D3DMetal only says on the process's
//! standard error, while it creates the pipeline, that it made it a no-op.
//! The game cannot read its own standard error back, so the launcher names
//! the file it goes to in `VICTORY_HOST_LOG`.

use std::io::{Read, Seek, SeekFrom};
use std::path::PathBuf;
use std::sync::OnceLock;

/// The size in D3DMetal's refusal of an over-limit mesh pipeline, if `log`
/// has one.
pub fn metal_mesh_refusal(log: &str) -> Option<u32> {
    log.rsplit("Total mesh size (").find_map(|after| {
        let (size, rest) = after.split_once(')')?;
        rest.starts_with(" exceeds the maximum mesh size")
            .then(|| size.parse().ok())?
    })
}

/// The file the host's standard error is written to.
pub struct HostLog {
    path: PathBuf,
}

impl HostLog {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        HostLog { path: path.into() }
    }

    /// The log `VICTORY_HOST_LOG` names, if set.
    pub fn from_env() -> Option<&'static HostLog> {
        static LOG: OnceLock<Option<HostLog>> = OnceLock::new();
        LOG.get_or_init(|| {
            std::env::var_os("VICTORY_HOST_LOG")
                .filter(|p| !p.is_empty())
                .map(HostLog::new)
        })
        .as_ref()
    }

    /// Runs `create(false)` and returns what it made, with the size
    /// D3DMetal refused it for, if it did. A refusal names no shader and
    /// other threads create pipelines meanwhile, so one seen is confirmed
    /// by `create(true)`, which has to make the host compile the same
    /// pipeline again (not load it) and draw the same refusal. Nothing is
    /// locked: a creation the host never returns from must not stop the
    /// others. An unreadable log is an error: silence must not pass for
    /// acceptance.
    pub fn watch<T>(
        &self,
        mut create: impl FnMut(bool) -> T,
    ) -> (T, std::io::Result<Option<u32>>) {
        let before = self.length();
        let made = create(false);
        let refused = before.and_then(|before| {
            let Some(first) = self.refusal_since(before)? else {
                return Ok(None);
            };
            let before = self.length()?;
            drop(create(true));
            Ok(self.refusal_since(before)?.filter(|&again| again == first))
        });
        (made, refused)
    }

    /// The log, open at its end, and its length. Found by seeking, never
    /// from the file's metadata: under Wine that asks the mount manager for
    /// the volume (`NtQueryVolumeInformationFile`), and pipeline workers
    /// have been seen never to return from it.
    fn open_at_end(&self) -> std::io::Result<(std::fs::File, u64)> {
        let mut file = std::fs::File::open(&self.path)?;
        let length = file.seek(SeekFrom::End(0))?;
        Ok((file, length))
    }

    fn length(&self) -> std::io::Result<u64> {
        Ok(self.open_at_end()?.1)
    }

    /// The last refusal written after the log's first `start` bytes.
    fn refusal_since(&self, start: u64) -> std::io::Result<Option<u32>> {
        let (mut file, end) = self.open_at_end()?;
        file.seek(SeekFrom::Start(start))?;
        // No further than the log reached just now: it may keep growing.
        let mut written = vec![0; end.saturating_sub(start) as usize];
        file.read_exact(&mut written)?;
        Ok(metal_mesh_refusal(&String::from_utf8_lossy(&written)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    const REFUSAL: &str = "[GetRenderPipelineState:1795][ERROR] Failed to create pipeline state: \
        Error Domain=AGXMetalG17G Code=3 \"Total mesh size (33280) exceeds the maximum mesh size \
        allowed (32768)\" UserInfo={NSLocalizedDescription=Total mesh size (33280) exceeds the \
        maximum mesh size allowed (32768)}, vs=,fs=1,gs=,hs=,ds=, marking PSO(1957) as no-op\n";

    #[test]
    fn reads_the_size_of_a_refusal() {
        assert_eq!(metal_mesh_refusal(REFUSAL), Some(33_280));
        assert_eq!(metal_mesh_refusal("host mesh pipeline bytes=33280"), None);
        assert_eq!(metal_mesh_refusal("Total mesh size (x) exceeds the maximum mesh size"), None);
    }

    #[test]
    fn a_refusal_counts_only_if_creating_again_draws_it_again() {
        let path = std::env::temp_dir().join(format!("victory-host-log-{}", std::process::id()));
        std::fs::write(&path, REFUSAL).unwrap();
        let log = HostLog::new(&path);
        let append = || {
            let mut file = std::fs::OpenOptions::new().append(true).open(&path).unwrap();
            file.write_all(REFUSAL.as_bytes()).unwrap();
        };
        // An older refusal is not this creation's, and nothing is made twice.
        let mut made = 0;
        assert_eq!(log.watch(|_| made += 1).1.unwrap(), None);
        assert_eq!(made, 1);
        assert_eq!(log.watch(|_| append()).1.unwrap(), Some(33_280));
        // Another thread's refusal, written during the first creation only.
        let other = |again: bool| {
            if !again {
                append();
            }
        };
        assert_eq!(log.watch(other).1.unwrap(), None);
        std::fs::remove_file(&path).unwrap();
        assert!(log.watch(|_| ()).1.is_err());
    }

    /// One creation that never returns holds up no other.
    #[test]
    fn a_stuck_creation_stops_no_other() {
        let path = std::env::temp_dir().join(format!("victory-stuck-log-{}", std::process::id()));
        std::fs::write(&path, "").unwrap();
        let log = HostLog::new(&path);
        let (entered, wait_entered) = std::sync::mpsc::channel();
        let (release, wait_release) = std::sync::mpsc::channel::<()>();
        std::thread::scope(|scope| {
            let log = &log;
            let mut wait_release = Some(wait_release);
            scope.spawn(move || {
                let _ = log.watch(|_| {
                    entered.send(()).unwrap();
                    // Ends when released, or when the test fails.
                    if let Some(wait) = wait_release.take() {
                        let _ = wait.recv_timeout(std::time::Duration::from_secs(10));
                    }
                });
            });
            wait_entered.recv().unwrap();
            let started = std::time::Instant::now();
            assert_eq!(log.watch(|_| ()).1.unwrap(), None);
            assert!(started.elapsed() < std::time::Duration::from_secs(5));
            release.send(()).unwrap();
        });
        std::fs::remove_file(&path).unwrap();
    }
}
