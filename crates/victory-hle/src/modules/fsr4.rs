//! Fixed-resolution FSR 4 configurations shipped by the title.
//!
//! Off unless `VICTORY_FSR4=720p`: a preset changes the size of what the
//! upscaler writes.

use std::sync::OnceLock;

use victory_gpu::console::Console;

/// One of the fixed-size FSR 4 shader configurations shipped by the title.
///
/// `output` is the largest output the FSR context is configured for, not the
/// size of every dispatch. A dispatch may use a smaller output, provided it
/// fits this configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Preset {
    pub(crate) render: [u32; 2],
    pub(crate) output: [u32; 2],
}

struct Row {
    console: Console,
    preset: Preset,
}

/// Series S's 720p display mode still uses the 1080p FSR presentation
/// configuration: it renders the world at 1280x720, then FSR writes its
/// 1920x1080 presentation surface. Keeping the context at that maximum lets
/// its 1280x720 dispatch fit the shipped Quality shader tables.
const PRESETS: &[Row] = &[Row {
    console: Console::SeriesS,
    preset: Preset {
        render: [1280, 720],
        output: [1920, 1080],
    },
}];

/// Whether `VICTORY_FSR4`'s value asks for the 720p preset: `720p` alone
/// does; unset or anything else leaves every context as the title made it.
fn asks_720p(setting: Option<&str>) -> bool {
    setting.is_some_and(|v| v.trim().eq_ignore_ascii_case("720p"))
}

/// [`asks_720p`] of the environment, read once.
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let setting = std::env::var("VICTORY_FSR4").ok();
        let on = asks_720p(setting.as_deref());
        if on {
            tracing::info!("VICTORY_FSR4=720p: Series S 720p contexts take the 1080p FSR preset");
        } else if let Some(setting) = setting.filter(|v| !matches!(v.as_str(), "" | "0")) {
            tracing::warn!(%setting, "VICTORY_FSR4 ignored: the only preset is 720p");
        }
        on
    })
}

/// The fixed FSR 4 configuration for this context, if it has one.
///
/// The title may initially name its 720p display size as `max_output`; accept
/// that spelling too, but only for the known Series S row. This keeps other
/// contexts and console profiles byte-for-byte as the title requested.
pub(crate) fn preset(console: Console, render: [u32; 2], output: [u32; 2]) -> Option<Preset> {
    PRESETS.iter().find_map(|row| {
        (row.console == console
            && row.preset.render == render
            && matches!(output, [1280, 720] | [1920, 1080]))
        .then_some(row.preset)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_720p_setting_turns_the_preset_on() {
        assert!(asks_720p(Some("720p")));
        assert!(asks_720p(Some(" 720P ")));
        for off in [None, Some(""), Some("0"), Some("1"), Some("1080p")] {
            assert!(!asks_720p(off), "{off:?}");
        }
    }

    #[test]
    fn series_s_720p_uses_the_shipped_1080p_preset() {
        assert_eq!(
            preset(Console::SeriesS, [1280, 720], [1280, 720]),
            Some(Preset {
                render: [1280, 720],
                output: [1920, 1080],
            })
        );
        assert_eq!(
            preset(Console::SeriesS, [1280, 720], [1920, 1080]),
            preset(Console::SeriesS, [1280, 720], [1280, 720])
        );
        assert_eq!(preset(Console::SeriesX, [1280, 720], [1280, 720]), None);
        assert_eq!(preset(Console::SeriesS, [960, 540], [1280, 720]), None);
    }
}
