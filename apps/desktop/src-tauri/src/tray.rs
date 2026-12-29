use std::sync::Mutex;

use tauri::image::Image;
use tauri::menu::{Menu, MenuItem, PredefinedMenuItem};
use tauri::tray::TrayIconBuilder;
use tauri::{App, AppHandle, Manager, Wry};

use crate::{shortcuts, updater};

const TRAY_ICON_PNG: &[u8] = include_bytes!("../icons/tray-icon.png");
const TRAY_ID: &str = "mote-tray";
const DEFAULT_TOOLTIP: &str = "Mote — 零摩擦本地笔记";
const DEFAULT_TOOLTIP_EN: &str = "Mote — Frictionless Local Notes";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrayLanguage {
    Zh,
    En,
}

impl TrayLanguage {
    pub fn from_tag(raw: &str) -> Self {
        let lower = raw.trim().to_ascii_lowercase();
        if lower == "en" || lower.starts_with("en-") || lower.starts_with("en_") {
            Self::En
        } else if lower == "zh" || lower.starts_with("zh-") || lower.starts_with("zh_") {
            Self::Zh
        } else {
            Self::detect_system()
        }
    }

    pub fn detect_system() -> Self {
        for key in ["LC_ALL", "LC_MESSAGES", "LANG"] {
            if let Ok(val) = std::env::var(key) {
                let lower = val.trim().to_ascii_lowercase();
                if lower.starts_with("zh") {
                    return Self::Zh;
                }
                if lower.starts_with("en") {
                    return Self::En;
                }
            }
        }
        Self::Zh
    }

    /// 初始托盘语言：前端启动挂载后会立即通过 `set_tray_language` 同步真实解析后的语言
    pub fn from_config_or_system() -> Self {
        Self::detect_system()
    }

    fn show_main_label(self) -> &'static str {
        match self {
            Self::Zh => "显示 Mote 主窗口",
            Self::En => "Show Mote",
        }
    }

    fn quick_capture_label(self) -> &'static str {
        match self {
            Self::Zh => "新建速记",
            Self::En => "Quick Capture",
        }
    }

    fn quick_search_label(self) -> &'static str {
        match self {
            Self::Zh => "瞬查笔记",
            Self::En => "Quick Search",
        }
    }

    fn check_updates_label(self, available_version: Option<&str>) -> String {
        match (self, available_version.map(str::trim).filter(|v| !v.is_empty())) {
            (Self::Zh, Some(ver)) => format!("发现新版本 v{}…", ver),
            (Self::Zh, None) => "检查更新…".to_string(),
            (Self::En, Some(ver)) => format!("Update Available v{}…", ver),
            (Self::En, None) => "Check for Updates…".to_string(),
        }
    }

    fn quit_label(self) -> &'static str {
        match self {
            Self::Zh => "退出 Mote",
            Self::En => "Quit Mote",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrayRecordingState {
    Idle,
    Starting,
    Recording,
    Paused,
    Stopping,
}

impl TrayRecordingState {
    #[allow(dead_code)]
    pub fn menu_spec(self) -> (&'static str, bool, &'static str) {
        self.menu_spec_for(TrayLanguage::Zh)
    }

    pub fn menu_spec_for(self, lang: TrayLanguage) -> (&'static str, bool, &'static str) {
        match (lang, self) {
            (TrayLanguage::Zh, Self::Idle) => ("开始录制", true, DEFAULT_TOOLTIP),
            (TrayLanguage::Zh, Self::Starting) => {
                ("正在启动录制…", false, "Mote — 正在启动录制…")
            }
            (TrayLanguage::Zh, Self::Recording) => ("停止录制", true, "Mote — 正在录制…"),
            (TrayLanguage::Zh, Self::Paused) => {
                ("停止录制（已暂停）", true, "Mote — 录音已暂停")
            }
            (TrayLanguage::Zh, Self::Stopping) => {
                ("正在保存录制…", false, "Mote — 正在保存录制…")
            }
            (TrayLanguage::En, Self::Idle) => ("Start Recording", true, DEFAULT_TOOLTIP_EN),
            (TrayLanguage::En, Self::Starting) => {
                ("Starting Recording…", false, "Mote — Starting Recording…")
            }
            (TrayLanguage::En, Self::Recording) => {
                ("Stop Recording", true, "Mote — Recording…")
            }
            (TrayLanguage::En, Self::Paused) => (
                "Stop Recording (Paused)",
                true,
                "Mote — Recording Paused",
            ),
            (TrayLanguage::En, Self::Stopping) => {
                ("Saving Recording…", false, "Mote — Saving Recording…")
            }
        }
    }
}

struct TrayHandles {
    show_main_item: Mutex<MenuItem<Wry>>,
    quick_capture_item: Mutex<MenuItem<Wry>>,
    record_item: Mutex<MenuItem<Wry>>,
    quick_search_item: Mutex<MenuItem<Wry>>,
    check_updates_item: Mutex<MenuItem<Wry>>,
    quit_item: Mutex<MenuItem<Wry>>,
    language: Mutex<TrayLanguage>,
    available_update_version: Mutex<Option<String>>,
}

pub fn setup_tray(app: &App) -> tauri::Result<()> {
    let lang = TrayLanguage::from_config_or_system();
    let (record_label, record_enabled, initial_tooltip) =
        TrayRecordingState::Idle.menu_spec_for(lang);
    let check_updates_text = lang.check_updates_label(None);

    // 移除硬编码 accelerator，避免自定义快捷键后菜单显示过期以及与全局快捷键/前端 ⌘K 双触发竞争
    let show_main = MenuItem::with_id(app, "show_main", lang.show_main_label(), true, None::<&str>)?;
    let quick_capture = MenuItem::with_id(
        app,
        "quick_capture",
        lang.quick_capture_label(),
        true,
        None::<&str>,
    )?;
    let toggle_recording = MenuItem::with_id(
        app,
        "toggle_recording",
        record_label,
        record_enabled,
        None::<&str>,
    )?;
    let quick_search = MenuItem::with_id(
        app,
        "quick_search",
        lang.quick_search_label(),
        true,
        None::<&str>,
    )?;
    let sep1 = PredefinedMenuItem::separator(app)?;
    let check_updates = MenuItem::with_id(
        app,
        "check_updates",
        check_updates_text,
        true,
        None::<&str>,
    )?;
    let sep2 = PredefinedMenuItem::separator(app)?;
    let quit = MenuItem::with_id(app, "quit", lang.quit_label(), true, None::<&str>)?;

    let menu = Menu::with_items(
        app,
        &[
            &show_main,
            &quick_capture,
            &toggle_recording,
            &quick_search,
            &sep1,
            &check_updates,
            &sep2,
            &quit,
        ],
    )?;

    app.manage(TrayHandles {
        show_main_item: Mutex::new(show_main),
        quick_capture_item: Mutex::new(quick_capture),
        record_item: Mutex::new(toggle_recording),
        quick_search_item: Mutex::new(quick_search),
        check_updates_item: Mutex::new(check_updates),
        quit_item: Mutex::new(quit),
        language: Mutex::new(lang),
        available_update_version: Mutex::new(None),
    });

    let icon = Image::from_bytes(TRAY_ICON_PNG)?;

    TrayIconBuilder::with_id(TRAY_ID)
        .icon_templated(icon)
        .tooltip(initial_tooltip)
        .menu(&menu)
        .show_menu_on_left_click(true)
        .on_menu_event(|app_handle, event| match event.id.as_ref() {
            "show_main" => shortcuts::open_main_window(app_handle, None),
            "quick_capture" => shortcuts::toggle_quick_capture(app_handle),
            "toggle_recording" => shortcuts::trigger_toggle_recording(app_handle),
            "quick_search" => shortcuts::trigger_quick_search(app_handle),
            "check_updates" => updater::open_about_update_settings(app_handle),
            "quit" => {
                let handle = app_handle.clone();
                // 在后台线程优雅停止录音与清理任务后再退出，避免卡死托盘主事件循环
                std::thread::spawn(move || {
                    crate::graceful_shutdown(&handle);
                    handle.exit(0);
                });
            }
            _ => {}
        })
        .build(app)?;

    Ok(())
}

/// 非阻塞派发至主线程，直接读取 `RecordingManager::tray_state()` 的最新权威状态并同步更新托盘菜单与 tooltip：
/// 1. 绝不在后台线程阻塞等待 AppKit 主线程（杜绝与原生弹窗/模态面板互锁）；
/// 2. 彻底根治并发状态切换导致的托盘状态乱序覆盖。
pub fn update_tray_recording_state(app: &AppHandle) {
    let app_handle = app.clone();
    let _ = app.run_on_main_thread(move || {
        let state = app_handle
            .try_state::<crate::state::AppState>()
            .map(|st| st.recording.tray_state())
            .unwrap_or(TrayRecordingState::Idle);
        let lang = app_handle
            .try_state::<TrayHandles>()
            .and_then(|h| h.language.lock().ok().map(|g| *g))
            .unwrap_or(TrayLanguage::Zh);
        let (label, enabled, tooltip) = state.menu_spec_for(lang);
        if let Some(handles) = app_handle.try_state::<TrayHandles>() {
            if let Ok(item) = handles.record_item.lock() {
                let _ = item.set_text(label);
                let _ = item.set_enabled(enabled);
            }
        }
        if let Some(tray) = app_handle.tray_by_id(TRAY_ID) {
            let _ = tray.set_tooltip(Some(tooltip));
        }
    });
}

/// 非阻塞派发至主线程动态更新托盘菜单中的「检查更新」条目文案
pub fn update_tray_update_label(app: &AppHandle, available_version: Option<&str>) {
    let version_owned = available_version
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);
    let app_handle = app.clone();
    let _ = app.run_on_main_thread(move || {
        let Some(handles) = app_handle.try_state::<TrayHandles>() else {
            return;
        };
        if let Ok(mut slot) = handles.available_update_version.lock() {
            *slot = version_owned.clone();
        }
        let lang = handles
            .language
            .lock()
            .ok()
            .map(|g| *g)
            .unwrap_or(TrayLanguage::Zh);
        let label = lang.check_updates_label(version_owned.as_deref());
        if let Ok(item) = handles.check_updates_item.lock() {
            let _ = item.set_text(label);
        };
    });
}

/// 非阻塞派发至主线程，按最新语言设置即时刷新全部托盘菜单文案与 tooltip
pub fn set_tray_language(app: &AppHandle, language: &str) {
    let target_lang = TrayLanguage::from_tag(language);
    let app_handle = app.clone();
    let _ = app.run_on_main_thread(move || {
        let Some(handles) = app_handle.try_state::<TrayHandles>() else {
            return;
        };
        if let Ok(mut slot) = handles.language.lock() {
            *slot = target_lang;
        }
        let avail_ver = handles
            .available_update_version
            .lock()
            .ok()
            .and_then(|g| g.clone());
        let rec_state = app_handle
            .try_state::<crate::state::AppState>()
            .map(|st| st.recording.tray_state())
            .unwrap_or(TrayRecordingState::Idle);
        let (rec_label, rec_enabled, tooltip) = rec_state.menu_spec_for(target_lang);

        if let Ok(item) = handles.show_main_item.lock() {
            let _ = item.set_text(target_lang.show_main_label());
        }
        if let Ok(item) = handles.quick_capture_item.lock() {
            let _ = item.set_text(target_lang.quick_capture_label());
        }
        if let Ok(item) = handles.record_item.lock() {
            let _ = item.set_text(rec_label);
            let _ = item.set_enabled(rec_enabled);
        }
        if let Ok(item) = handles.quick_search_item.lock() {
            let _ = item.set_text(target_lang.quick_search_label());
        }
        if let Ok(item) = handles.check_updates_item.lock() {
            let _ = item.set_text(target_lang.check_updates_label(avail_ver.as_deref()));
        }
        if let Ok(item) = handles.quit_item.lock() {
            let _ = item.set_text(target_lang.quit_label());
        }
        if let Some(tray) = app_handle.tray_by_id(TRAY_ID) {
            let _ = tray.set_tooltip(Some(tooltip));
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tray_recording_state_menu_specs_are_consistent() {
        assert_eq!(
            TrayRecordingState::Idle.menu_spec(),
            ("开始录制", true, DEFAULT_TOOLTIP)
        );
        assert!(!TrayRecordingState::Starting.menu_spec().1);
        assert_eq!(TrayRecordingState::Recording.menu_spec().0, "停止录制");
        assert!(TrayRecordingState::Recording.menu_spec().1);
        assert!(TrayRecordingState::Paused.menu_spec().1);
        assert!(!TrayRecordingState::Stopping.menu_spec().1);
    }

    #[test]
    fn tray_i18n_supports_zh_and_en() {
        assert_eq!(TrayLanguage::from_tag("en"), TrayLanguage::En);
        assert_eq!(TrayLanguage::from_tag("en-US"), TrayLanguage::En);
        assert_eq!(TrayLanguage::from_tag("zh-CN"), TrayLanguage::Zh);
        assert_eq!(
            TrayRecordingState::Idle.menu_spec_for(TrayLanguage::En),
            ("Start Recording", true, DEFAULT_TOOLTIP_EN)
        );
        assert_eq!(
            TrayRecordingState::Recording.menu_spec_for(TrayLanguage::En).0,
            "Stop Recording"
        );
        assert_eq!(
            TrayLanguage::En.check_updates_label(Some("0.3.0")),
            "Update Available v0.3.0…"
        );
        assert_eq!(
            TrayLanguage::Zh.check_updates_label(Some("0.3.0")),
            "发现新版本 v0.3.0…"
        );
    }
}
