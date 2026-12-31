// Interactive Earth preview embedding `strata_earth::EarthView` alongside floating
// top-right Strata HUD controls, external keybind handling, realistic 2.5D atmosphere,
// unified weather API controls, GPU ocean waves/coastal surf, and live raycast 3D placement.

mod assets;
mod debug_panel;
mod hud;
mod presets;
mod providers;
mod run;
mod scene_presets;
#[cfg(test)]
mod tests;

pub use run::run;
