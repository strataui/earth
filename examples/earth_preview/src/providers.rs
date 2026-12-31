use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use strata::prelude::*;
use strata_earth::{EarthView, TileProviderConfig, TileProviderPreset};

pub(crate) fn control_btn<F>(label: String, active: bool, on_click: F) -> View
where
    F: Fn(strata_dom::Event) + 'static,
{
    let tone = if active {
        "bg-indigo-600/90 border-indigo-400/70 text-white"
    } else {
        "bg-neutral-900/80 border-neutral-700/70 text-neutral-300 hover:bg-neutral-800/90 hover:text-white"
    };
    rsx! {
        <button
            class={format!("px-2.5 py-1 rounded-lg border text-[11px] font-medium cursor-pointer select-none whitespace-nowrap transition-colors {}", tone)}
            onclick={on_click}
        >
            <span>{label}</span>
        </button>
    }
}

pub(crate) fn seed_provider_api_keys_from_env() -> HashMap<TileProviderPreset, String> {
    let mut keys = HashMap::new();
    if let Ok(tok) = std::env::var("MAPBOX_ACCESS_TOKEN") {
        let trimmed = tok.trim().to_string();
        if !trimmed.is_empty() {
            keys.insert(TileProviderPreset::MapboxSatellite, trimmed.clone());
            keys.insert(TileProviderPreset::MapboxStreets, trimmed);
        }
    }
    if let Ok(tok) = std::env::var("MAPTILER_API_KEY") {
        let trimmed = tok.trim().to_string();
        if !trimmed.is_empty() {
            keys.insert(TileProviderPreset::MapTilerSatellite, trimmed);
        }
    }
    keys
}

pub(crate) fn apply_provider_with_saved_key(
    earth: &EarthView,
    preset: TileProviderPreset,
    keys: &HashMap<TileProviderPreset, String>,
) {
    let mut cfg = TileProviderConfig::preset(preset);
    if preset.requires_api_key() {
        if let Some(saved) = keys.get(&preset) {
            let trimmed = saved.trim();
            if !trimmed.is_empty() {
                cfg = cfg.with_api_key(trimmed.to_string());
            }
        }
    }
    earth.set_tile_provider(cfg);
}

pub(crate) fn render_provider_dropdown_menu(
    cur_preset: TileProviderPreset,
    earth: &EarthView,
    active_preset: &Signal<TileProviderPreset>,
    menu_open: &Signal<bool>,
    api_keys: &Rc<RefCell<HashMap<TileProviderPreset, String>>>,
) -> View {
    const SECTIONS: &[(&str, &[TileProviderPreset])] = &[
        (
            "SATELLITE",
            &[
                TileProviderPreset::ArcGisWorldImagery,
                TileProviderPreset::GoogleSatellite,
                TileProviderPreset::GoogleHybrid,
                TileProviderPreset::BingAerial,
                TileProviderPreset::EoxSentinel2Cloudless,
            ],
        ),
        (
            "API KEY PROVIDERS",
            &[
                TileProviderPreset::MapboxSatellite,
                TileProviderPreset::MapboxStreets,
                TileProviderPreset::MapTilerSatellite,
            ],
        ),
        (
            "STREET & TOPO",
            &[
                TileProviderPreset::OpenStreetMap,
                TileProviderPreset::ArcGisWorldTopo,
                TileProviderPreset::ArcGisWorldStreet,
                TileProviderPreset::OpenTopoMap,
                TileProviderPreset::CartoVoyager,
                TileProviderPreset::CartoDarkMatter,
                TileProviderPreset::GoogleRoadmap,
            ],
        ),
    ];

    let keys_snap = api_keys.borrow().clone();
    let mut section_nodes: Vec<View> = Vec::with_capacity(SECTIONS.len());
    for &(title, presets) in SECTIONS {
        let mut items: Vec<View> = Vec::with_capacity(presets.len());
        for &preset in presets {
            let is_selected = preset == cur_preset;
            let has_key = keys_snap
                .get(&preset)
                .map(|k| !k.trim().is_empty())
                .unwrap_or(false);
            let e_pick = earth.clone();
            let preset_sig = active_preset.clone();
            let open_sig = menu_open.clone();
            let keys_pick = Rc::clone(api_keys);

            let row_cls = if is_selected {
                "w-full flex items-center justify-between gap-2 px-2.5 py-1.5 rounded-lg bg-indigo-600/85 text-white text-[11px] font-medium cursor-pointer select-none text-left"
            } else {
                "w-full flex items-center justify-between gap-2 px-2.5 py-1.5 rounded-lg text-neutral-200 hover:bg-neutral-800/90 text-[11px] font-medium cursor-pointer select-none text-left"
            };
            let badge = if preset.requires_api_key() {
                if has_key {
                    rsx! {
                        <span class="px-1.5 py-0.5 rounded bg-emerald-500/20 border border-emerald-400/40 text-emerald-300 text-[9px] font-mono">
                            "KEY OK"
                        </span>
                    }
                } else {
                    rsx! {
                        <span class="px-1.5 py-0.5 rounded bg-amber-500/20 border border-amber-400/40 text-amber-300 text-[9px] font-mono">
                            "KEY"
                        </span>
                    }
                }
            } else if preset == TileProviderPreset::EoxSentinel2Cloudless {
                rsx! {
                    <span class="px-1.5 py-0.5 rounded bg-sky-500/15 border border-sky-400/35 text-sky-300 text-[9px] font-mono">
                        "1-SRC"
                    </span>
                }
            } else {
                View::new(strata_dom::NodeBlueprint::fragment(Vec::new()))
            };

            items.push(rsx! {
                <button
                    key={format!("provider-opt-{}", preset.id())}
                    data-provider-option={preset.id()}
                    class={row_cls}
                    onclick={move |ev: strata_dom::Event| {
                        ev.stop_propagation();
                        preset_sig.set(preset);
                        open_sig.set(false);
                        apply_provider_with_saved_key(&e_pick, preset, &keys_pick.borrow());
                    }}
                >
                    <span>{preset.display_name()}</span>
                    {badge}
                </button>
            });
        }
        section_nodes.push(rsx! {
            <div class="flex flex-col gap-0.5">
                <div class="px-2 pt-1.5 pb-0.5 text-[9px] font-mono font-semibold text-neutral-500 select-none">
                    <span>{title}</span>
                </div>
                {items}
            </div>
        });
    }

    rsx! {
        <div
            data-earth-provider-menu="true"
            class="w-[228px] max-h-[420px] overflow-y-auto p-1.5 rounded-xl bg-neutral-950/95 border border-neutral-700/90 flex flex-col gap-1"
            onmousedown={|ev: strata_dom::Event| ev.stop_propagation()}
        >
            {section_nodes}
        </div>
    }
}

pub(crate) fn render_api_key_bar(
    cur_preset: TileProviderPreset,
    earth: &EarthView,
    active_preset: &Signal<TileProviderPreset>,
    api_keys: &Rc<RefCell<HashMap<TileProviderPreset, String>>>,
    api_key_rev: &Signal<u64>,
    clear_epoch: &Signal<u64>,
) -> View {
    if !cur_preset.requires_api_key() {
        return View::new(strata_dom::NodeBlueprint::fragment(Vec::new()));
    }

    let _rev = api_key_rev.get();
    let cur_clear_epoch = clear_epoch.get();
    let saved_key = api_keys
        .borrow()
        .get(&cur_preset)
        .cloned()
        .unwrap_or_default();
    let active_cfg = earth.tile_provider();
    let key_applied = active_cfg.id == cur_preset.id() && active_cfg.has_api_key();

    let status_badge = if key_applied {
        rsx! {
            <span class="px-1.5 py-0.5 rounded bg-emerald-500/20 border border-emerald-400/40 text-emerald-300 text-[9px] font-mono select-none">
                "ACTIVE"
            </span>
        }
    } else if !saved_key.trim().is_empty() {
        rsx! {
            <span class="px-1.5 py-0.5 rounded bg-sky-500/20 border border-sky-400/40 text-sky-300 text-[9px] font-mono select-none">
                "UNAPPLIED"
            </span>
        }
    } else {
        rsx! {
            <span class="px-1.5 py-0.5 rounded bg-amber-500/20 border border-amber-400/40 text-amber-300 text-[9px] font-mono select-none">
                "KEY REQUIRED"
            </span>
        }
    };

    let input_id = format!("earth-api-key-{}-{cur_clear_epoch}", cur_preset.id());
    let placeholder = cur_preset.api_key_placeholder();

    let keys_input = Rc::clone(api_keys);
    let keys_enter = Rc::clone(api_keys);
    let earth_enter = earth.clone();
    let rev_enter = api_key_rev.clone();

    let keys_blur = Rc::clone(api_keys);
    let earth_blur = earth.clone();
    let preset_blur = active_preset.clone();
    let rev_blur = api_key_rev.clone();

    let keys_apply = Rc::clone(api_keys);
    let earth_apply = earth.clone();
    let rev_apply = api_key_rev.clone();

    let keys_clear = Rc::clone(api_keys);
    let earth_clear = earth.clone();
    let rev_clear = api_key_rev.clone();
    let clear_sig = clear_epoch.clone();

    rsx! {
        <div
            data-earth-api-key-bar="true"
            class="w-full pt-1.5 mt-1 border-t border-neutral-800/90 flex flex-col gap-1.5"
            onmousedown={|ev: strata_dom::Event| ev.stop_propagation()}
        >
            <div class="flex items-center justify-between gap-2">
                <span class="text-[10px] font-mono text-neutral-400 select-none">
                    {format!("{} API Key (saved in RAM)", cur_preset.display_name())}
                </span>
                {status_badge}
            </div>
            <div class="flex items-center gap-1.5">
                <input
                    id={input_id.clone()}
                    key={input_id}
                    type="text"
                    value={saved_key}
                    placeholder={placeholder}
                    class="flex-1 min-w-[200px] h-[28px] px-2.5 rounded-lg bg-neutral-900 border border-neutral-700/80 text-neutral-100 placeholder-neutral-500 text-[11px] font-mono outline-none"
                    oninput={move |val: String| {
                        keys_input.borrow_mut().insert(cur_preset, val);
                    }}
                    onkeydown={move |ev: strata_dom::Event| {
                        ev.stop_propagation();
                        if ev.key == "Enter" {
                            apply_provider_with_saved_key(
                                &earth_enter,
                                cur_preset,
                                &keys_enter.borrow(),
                            );
                            rev_enter.set(rev_enter.untracked_get().wrapping_add(1));
                        }
                    }}
                    onblur={move |_| {
                        if preset_blur.untracked_get() == cur_preset {
                            let has_saved = keys_blur
                                .borrow()
                                .get(&cur_preset)
                                .is_some_and(|k| !k.trim().is_empty());
                            if has_saved {
                                apply_provider_with_saved_key(
                                    &earth_blur,
                                    cur_preset,
                                    &keys_blur.borrow(),
                                );
                                rev_blur.set(rev_blur.untracked_get().wrapping_add(1));
                            }
                        }
                    }}
                />
                <button
                    data-earth-api-key-apply="true"
                    class="px-2.5 py-1 rounded-lg border bg-indigo-600/90 border-indigo-400/70 text-white text-[11px] font-medium cursor-pointer select-none whitespace-nowrap"
                    onclick={move |ev: strata_dom::Event| {
                        ev.stop_propagation();
                        apply_provider_with_saved_key(
                            &earth_apply,
                            cur_preset,
                            &keys_apply.borrow(),
                        );
                        rev_apply.set(rev_apply.untracked_get().wrapping_add(1));
                    }}
                >
                    <span>"Apply"</span>
                </button>
                <button
                    data-earth-api-key-clear="true"
                    class="px-2 py-1 rounded-lg border bg-neutral-900/80 border-neutral-700/70 text-neutral-300 hover:bg-neutral-800/90 hover:text-white text-[11px] font-medium cursor-pointer select-none whitespace-nowrap"
                    onclick={move |ev: strata_dom::Event| {
                        ev.stop_propagation();
                        keys_clear.borrow_mut().remove(&cur_preset);
                        apply_provider_with_saved_key(
                            &earth_clear,
                            cur_preset,
                            &keys_clear.borrow(),
                        );
                        clear_sig.set(clear_sig.untracked_get().wrapping_add(1));
                        rev_clear.set(rev_clear.untracked_get().wrapping_add(1));
                    }}
                >
                    <span>"Clear"</span>
                </button>
            </div>
        </div>
    }
}
