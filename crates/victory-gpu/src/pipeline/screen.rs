//! Passes over the screen get pipeline workers and a longer wait of their
//! own (ports halfwave50 `616de83` / Belobug `18e57db`).
//!
//! The title fills its lighting tables (`PS_IntegrateEnvBRDF*`,
//! `PS_AreaLightIlluminance`) with full-screen draws it makes once, at the
//! world's first frame. Queued behind a world's worth of other pipelines,
//! theirs were not made in time and the draws were dropped.
//!
//! A pipeline counts as a screen pass when it has a vertex shader, no
//! vertex input, no depth or stencil test, and draws triangles.
//!
//! `VICTORY_SCREEN_PASS_WAIT=<seconds>` enables this and sets the wait (1 to
//! 25 seconds; `on` = 15 s). Default OFF (unset or `0`: no pipeline is a
//! screen pass and no extra worker starts).

use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Workers that make screen passes and nothing else.
pub(super) const WORKERS: usize = 2;

const DEFAULT_ON: Duration = Duration::from_secs(15);
/// The title's watchdog ends a run whose frame takes 30 s.
const LONGEST: Duration = Duration::from_secs(25);

/// How long the title may wait for screen passes between two presents;
/// `None` when `VICTORY_SCREEN_PASS_WAIT` is unset or `0` (default OFF).
pub(super) fn budget() -> Option<Duration> {
    static BUDGET: OnceLock<Option<Duration>> = OnceLock::new();
    *BUDGET.get_or_init(|| parse(std::env::var("VICTORY_SCREEN_PASS_WAIT").ok().as_deref()))
}

/// The budget a value of the variable stands for: unset / `0` / invalid is
/// off (`None`); `on` is 15 s; whole seconds > 0 clamp to [`LONGEST`].
fn parse(value: Option<&str>) -> Option<Duration> {
    let v = value?.trim();
    if v.is_empty() || v == "0" || v.eq_ignore_ascii_case("off") {
        return None;
    }
    if v.eq_ignore_ascii_case("on") {
        return Some(DEFAULT_ON);
    }
    let s: u64 = v.parse().ok()?;
    (s > 0).then(|| Duration::from_secs(s).min(LONGEST))
}

/// Where the long wait stands.
struct Waits {
    window: Option<(u64, Instant)>,
    open: u64,
    total: u64,
    late: bool,
}

impl Waits {
    fn left(&mut self, presents: u64, now: Instant, budget: Duration) -> Option<Duration> {
        if self.late {
            return None;
        }
        let end = match self.window {
            Some((p, end)) if p == presents => end,
            _ => {
                self.window = Some((presents, now + budget));
                now + budget
            }
        };
        let left = end.saturating_duration_since(now);
        (!left.is_zero()).then_some(left)
    }

    fn ran_out(&mut self) -> bool {
        let news = !self.late && self.open > 0;
        self.late |= news;
        news
    }

    fn made(&mut self) -> bool {
        self.open = self.open.saturating_sub(1);
        self.open == 0 && std::mem::take(&mut self.late)
    }
}

static WAITS: Mutex<Waits> = Mutex::new(Waits {
    window: None,
    open: 0,
    total: 0,
    late: false,
});

fn waits() -> std::sync::MutexGuard<'static, Waits> {
    WAITS.lock().unwrap_or_else(|e| e.into_inner())
}

pub(super) fn left(presents: u64) -> Option<Duration> {
    waits().left(presents, Instant::now(), budget()?)
}

pub(super) fn queued() {
    let mut waits = waits();
    waits.open += 1;
    waits.total += 1;
}

pub(super) fn total() -> u64 {
    waits().total
}

pub(super) fn made() {
    if waits().made() {
        tracing::info!("screen-pass pipelines all made: they have their long wait again");
    }
}

pub(super) fn ran_out() {
    let mut waits = waits();
    if waits.ran_out() {
        tracing::warn!(
            being_made = waits.open,
            queued_so_far = waits.total,
            "the wait for screen-pass pipelines ran out: their draws are dropped, and they wait as \
             the others do until all are made (VICTORY_SCREEN_PASS_WAIT)"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn new() -> Waits {
        Waits {
            window: None,
            open: 0,
            total: 0,
            late: false,
        }
    }

    #[test]
    fn the_variable_sets_the_wait_and_defaults_off() {
        assert_eq!(parse(None), None);
        assert_eq!(parse(Some("")), None);
        assert_eq!(parse(Some("soon")), None);
        assert_eq!(parse(Some("-1")), None);
        assert_eq!(parse(Some("0")), None);
        assert_eq!(parse(Some("off")), None);
        assert_eq!(parse(Some("on")), Some(DEFAULT_ON));
        assert_eq!(parse(Some(" 8 ")), Some(Duration::from_secs(8)));
        assert_eq!(parse(Some("20")), Some(Duration::from_secs(20)));
        assert_eq!(parse(Some("600")), Some(LONGEST));
        assert!(DEFAULT_ON <= LONGEST && LONGEST < Duration::from_secs(30));
    }

    #[test]
    fn waits_between_two_presents_share_one_end() {
        let (mut w, t, budget) = (new(), Instant::now(), Duration::from_secs(15));
        let s = Duration::from_secs;
        assert_eq!(w.left(7, t, budget), Some(s(15)));
        assert_eq!(w.left(7, t + s(14), budget), Some(s(1)));
        assert_eq!(w.left(7, t + s(15), budget), None);
        assert_eq!(w.left(7, t + s(40), budget), None);
        assert_eq!(w.left(8, t + s(40), budget), Some(s(15)));
    }

    #[test]
    fn a_wait_that_runs_out_is_not_repeated() {
        let (mut w, t, budget) = (new(), Instant::now(), Duration::from_secs(15));
        (w.open, w.late) = (2, false);
        assert!(w.left(1, t, budget).is_some());
        assert!(w.ran_out());
        assert!(!w.ran_out());
        assert_eq!(w.left(1, t, budget), None);
        assert_eq!(w.left(2, t, budget), None);
        assert!(!w.made());
        assert_eq!(w.left(3, t, budget), None);
        assert!(w.made());
        assert_eq!(w.left(4, t, budget), Some(budget));
    }

    #[test]
    fn nothing_is_late_once_all_are_made() {
        let mut w = new();
        w.open = 1;
        assert!(!w.made());
        assert!(!w.ran_out());
        assert!(!w.late);
    }
}
