mod audio;
mod commands;
mod ecosystem;
mod shortcuts;
mod state;
mod tray;
mod updater;

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

use mote_core::local_asr::LocalAsrManager;
use mote_core::{default_vault_path, resolve_vault_path, GlobalConfig};
use tauri::{AppHandle, Manager, RunEvent, WindowEvent};

use crate::shortcuts::ShortcutRegistration;
use crate::state::{
    build_shared_embedder, build_shared_reranker, emit_vault_changed, open_vault_bundle, AppState,
    EmbeddingBackfillWorker, SharedResources, SharedVaultHandles, VaultRuntime,
};

static SHUTDOWN_STARTED: AtomicBool = AtomicBool::new(false);

/// 应用退出前的幂等优雅收尾：
/// 1. 取消活跃的后台全库重算任务；
/// 2. 若有正在进行的录音，先完整停止、转码 `.m4a` 并挂载回笔记 Frontmatter，绝不丢失会议录音；
/// 3. 优雅停止后台 Embedding 回填 worker。
pub fn graceful_shutdown(app: &AppHandle) {
    if SHUTDOWN_STARTED.swap(true, Ordering::SeqCst) {
        return;
    }
    let Some(state) = app.try_state::<AppState>() else {
        return;
    };

    state.cancel_active_reindex();
    state.cancel_chunk_backfill();

    if let Some(stop_res) = state.recording.stop_if_active() {
        match stop_res {
            Ok((note_id, rec_meta, _segments)) => {
                // 退出前即使 runtime 锁曾 poisoned 也必须恢复内部句柄完成挂载，绝不丢失会议录音；
                // 使用 attach_recording_fast 且绝不入队向量计算，确保关应用时绝不唤醒本地 ONNX。
                let rt = state
                    .runtime
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                if let Err(err) = rt.vault.attach_recording_fast(&note_id, rec_meta) {
                    eprintln!(
                        "[mote-desktop] 退出前挂载录音至笔记 {} 失败: {}",
                        note_id, err
                    );
                } else {
                    eprintln!(
                        "[mote-desktop] 退出前已优雅保存并挂载录音至笔记 {}",
                        note_id
                    );
                }
            }
            Err(err) => {
                eprintln!("[mote-desktop] 退出前停止录音失败: {}", err);
            }
        }
    }

    // 等待任何由前端 `stop_card_recording` 触发且仍在 `attach_recording` 落盘途中的挂载完成
    state.recording.wait_for_finishing_attachments();

    state.backfill_worker.shutdown();
    state.history.shutdown();
}

/// 启动后在后台空闲窗口幂等补算既有长笔记的子块向量（不阻塞冷启动、受取消令牌与录音优先策略保护）。
fn spawn_startup_chunk_backfill(
    handles: SharedVaultHandles,
    recording: Arc<audio::RecordingManager>,
    cancel: Arc<AtomicBool>,
) {
    const INITIAL_DELAY_STEPS: usize = 15; // 15 * 200ms = 3s，避开首屏渲染与索引热启动
    const CHUNK_BACKFILL_BATCH_SIZE: usize = 16;

    std::thread::Builder::new()
        .name("mote-chunk-backfill".to_string())
        .spawn(move || {
            for _ in 0..INITIAL_DELAY_STEPS {
                if cancel.load(Ordering::Relaxed) {
                    return;
                }
                std::thread::sleep(Duration::from_millis(200));
            }

            let vault = match handles.open_vault() {
                Ok(v) => v,
                Err(err) => {
                    eprintln!("[mote-desktop] 后台长文子块补算打开共享 Vault 失败: {}", err);
                    return;
                }
            };

            // 先零推理为存量老库补齐子块 text_hash 与 region，避免首次编辑老笔记时退化为全量重算
            const LEGACY_WARM_BATCH_SIZE: usize = 64;
            let mut total_warmed = 0usize;
            loop {
                if cancel.load(Ordering::Relaxed) {
                    return;
                }
                match vault.warm_legacy_chunk_metadata(LEGACY_WARM_BATCH_SIZE) {
                    Ok(0) => break,
                    Ok(n) => {
                        total_warmed += n;
                        std::thread::sleep(Duration::from_millis(20));
                    }
                    Err(err) => {
                        eprintln!("[mote-desktop] 存量老库子块元数据预热异常: {}", err);
                        break;
                    }
                }
            }
            if total_warmed > 0 {
                eprintln!(
                    "[mote-desktop] 存量老库子块元数据零推理预热完成：共补齐 {} 条子块元数据",
                    total_warmed
                );
            }

            let mut total_processed = 0usize;
            loop {
                if cancel.load(Ordering::Relaxed) {
                    break;
                }
                // 录音优先：会议录制期间礼让暂停后台长文子块补算
                if recording.is_busy() {
                    std::thread::sleep(Duration::from_secs(2));
                    continue;
                }
                match vault.backfill_long_note_chunks_cancellable(&cancel, CHUNK_BACKFILL_BATCH_SIZE)
                {
                    Ok(0) => break,
                    Ok(n) => {
                        total_processed += n;
                        std::thread::sleep(Duration::from_millis(50));
                    }
                    Err(err) => {
                        eprintln!("[mote-desktop] 后台长文子块补算异常: {}", err);
                        break;
                    }
                }
            }

            if total_processed > 0 {
                eprintln!(
                    "[mote-desktop] 后台长文子块补算完成：共处理 {} 篇长笔记",
                    total_processed
                );
            }
        })
        .ok();
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_global_shortcut::Builder::new().build())
        .plugin(tauri_plugin_process::init())
        .plugin(tauri_plugin_updater::Builder::new().build())
        .setup(|app| {
            let mut config = GlobalConfig::load().unwrap_or_default();
            let vault_path = resolve_vault_path(None).unwrap_or_else(|_| config.vault_path.clone());
            config.vault_path = vault_path.clone();

            let suppressed_hashes: Arc<Mutex<HashMap<PathBuf, String>>> =
                Arc::new(Mutex::new(HashMap::new()));
            let shared_embedder = build_shared_embedder(&config);

            // 若配置的 Vault 目录因 macOS TCC 权限或外接盘不可用而无法打开，
            // 自动优雅回退至不受 TCC 限制的 ~/Mote，绝不闪退
            let bundle = match open_vault_bundle(
                app.handle(),
                &config,
                Some(Arc::clone(&shared_embedder)),
                Arc::clone(&suppressed_hashes),
            ) {
                Ok(ok) => ok,
                Err(first_err) => {
                    let fallback = default_vault_path();
                    eprintln!(
                        "[mote-desktop] 打开配置 Vault ({}) 失败: {}，自动回退至 {}",
                        config.vault_path.display(),
                        first_err,
                        fallback.display()
                    );
                    config.vault_path = fallback;
                    open_vault_bundle(
                        app.handle(),
                        &config,
                        Some(Arc::clone(&shared_embedder)),
                        Arc::clone(&suppressed_hashes),
                    )
                    .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?
                }
            };

            // 启动时注册全局快捷键（冲突时记录日志但不阻断启动）
            let initial_shortcuts = match shortcuts::rebind_shortcuts(
                app.handle(),
                &ShortcutRegistration::default(),
                Some(config.quick_capture_shortcut.as_str()),
                config.quick_search_shortcut.as_deref(),
            ) {
                Ok(reg) => reg,
                Err(err) => {
                    eprintln!("[mote-desktop] 启动时全局快捷键注册提示: {}", err);
                    ShortcutRegistration::default()
                }
            };

            let asr_manager = Arc::new(LocalAsrManager::from_config(&config));
            let shared_reranker = build_shared_reranker(&config);
            let recording = Arc::new(audio::RecordingManager::new());
            let chunk_backfill_cancel = Arc::new(AtomicBool::new(false));
            config.vault_path = bundle.vault_path.clone();
            let watcher_active = bundle.watcher.is_some();

            let initial_handles = SharedVaultHandles {
                vault_path: bundle.vault_path.clone(),
                config: config.clone(),
                embedder: Arc::clone(&bundle.embedder),
                vector_cache: bundle.vector_cache.clone(),
                suppressed_hashes: Arc::clone(&suppressed_hashes),
            };
            let backfill_worker = EmbeddingBackfillWorker::spawn(
                app.handle().clone(),
                initial_handles.clone(),
                Arc::clone(&recording),
            );

            // 启动后在后台空闲窗口执行一次幂等长文子块补算（不阻塞冷启动、受取消令牌与录音优先保护）
            spawn_startup_chunk_backfill(
                initial_handles.clone(),
                Arc::clone(&recording),
                Arc::clone(&chunk_backfill_cancel),
            );

            // 将非关键路径的过期回收站清理下沉到后台线程，加速冷启动首屏渲染
            let trash_retention_days = config.trash_retention_days;
            let app_for_purge = app.handle().clone();
            std::thread::Builder::new()
                .name("mote-startup-purge".to_string())
                .spawn(move || {
                    if let Ok(vault) = initial_handles.open_vault() {
                        if let Ok(purged) = vault.purge_expired_trash(trash_retention_days) {
                            if !purged.is_empty() {
                                emit_vault_changed(&app_for_purge, Vec::new(), None);
                            }
                        }
                    }
                })
                .ok();

            let current_version = app.package_info().version.to_string();

            app.manage(AppState {
                runtime: Arc::new(Mutex::new(VaultRuntime {
                    vault_path: bundle.vault_path.clone(),
                    vault: bundle.vault,
                    config: config.clone(),
                    watcher: bundle.watcher,
                    shortcuts: initial_shortcuts,
                })),
                shared: RwLock::new(SharedResources {
                    vault_path: bundle.vault_path,
                    config,
                    embedder: bundle.embedder,
                    reranker: shared_reranker,
                    vector_cache: bundle.vector_cache,
                    read_pool: bundle.read_pool,
                }),
                suppressed_hashes,
                watcher_active: AtomicBool::new(watcher_active),
                recording,
                asr_manager: Mutex::new(asr_manager),
                retranscribe_cancels: Arc::new(Mutex::new(std::collections::HashMap::new())),
                summary_cancels: Arc::new(Mutex::new(std::collections::HashMap::new())),
                reindex_generation: Arc::new(AtomicU64::new(0)),
                reindex_cancel: Mutex::new(Arc::new(AtomicBool::new(false))),
                chunk_backfill_cancel,
                backfill_worker,
                history: mote_core::HistoryRecorder::new(),
                updater: Arc::new(updater::UpdateManager::new(current_version)),
            });

            if let Err(err) = tray::setup_tray(app) {
                eprintln!("[mote-desktop] 初始化菜单栏托盘失败: {}", err);
            }

            Ok(())
        })
        .on_window_event(|window, event| match event {
            WindowEvent::CloseRequested { api, .. } => {
                let label = window.label();
                if label == "main" || label == "quick-capture" {
                    // 拦截关闭事件改为隐藏驻留菜单栏，确保全局快捷键与速记浮窗 50ms 随时可用
                    api.prevent_close();
                    let _ = window.hide();
                }
            }
            WindowEvent::Focused(false) => {
                if window.label() == "quick-capture"
                    && !shortcuts::should_ignore_quick_capture_blur()
                {
                    // 速记浮窗失焦后自动收起（仅隐藏不销毁），避免遮挡其他应用且保留热唤起
                    let _ = window.hide();
                }
            }
            _ => {}
        })
        .invoke_handler(tauri::generate_handler![
            commands::get_app_state,
            commands::list_notes,
            commands::list_stream,
            commands::list_timeline_months,
            commands::get_stream_cards_by_ids,
            commands::get_note_created_at,
            commands::touch_note,
            commands::merge_notes,
            commands::split_note,
            commands::update_pinned_streams,
            commands::delete_stream,
            commands::rename_stream,
            commands::get_note,
            commands::get_trashed_note,
            commands::reveal_note_in_finder,
            commands::export_note_to_docx,
            commands::create_note,
            commands::update_note_content,
            commands::organize_note,
            commands::ai_organize_note,
            commands::search_notes,
            commands::parse_natural_query,
            commands::ask_notes,
            commands::related_notes,
            commands::list_taxonomy,
            commands::get_stream_explorer,
            commands::audit_classification,
            commands::apply_classification_audit,
            commands::undo_classification_audit,
            commands::get_classification_rules,
            commands::save_classification_rules,
            commands::mark_stream_source,
            commands::trash_note,
            commands::restore_note,
            commands::purge_note,
            commands::restore_notes_batch,
            commands::purge_notes_batch,
            commands::empty_trash,
            commands::save_attachment,
            commands::get_config,
            commands::save_config,
            commands::get_ecosystem_status,
            commands::install_skill,
            commands::install_cli_command,
            commands::set_tray_language,
            commands::get_model_status,
            commands::download_model,
            commands::delete_model,
            commands::list_reranker_presets,
            commands::download_reranker_preset,
            commands::delete_reranker_preset,
            commands::test_reranker_connection,
            commands::test_embedding_connection,
            commands::test_llm_connection,
            commands::fetch_llm_models,
            commands::hide_quick_capture,
            commands::show_quick_capture,
            commands::set_quick_capture_blur_locked,
            commands::get_asr_model_status,
            commands::download_asr_model,
            commands::delete_asr_model,
            commands::get_asr_presets_snapshot,
            commands::download_asr_preset,
            commands::delete_asr_preset,
            commands::smoke_test_asr_preset,
            commands::test_asr_api_connection,
            commands::check_audio_permissions,
            commands::start_card_recording,
            commands::pause_card_recording,
            commands::resume_card_recording,
            commands::stop_card_recording,
            commands::get_active_recording_state,
            commands::get_note_transcript,
            commands::delete_note_recording,
            commands::pick_audio_file,
            commands::import_note_recording,
            commands::retranscribe_note_recording,
            commands::cancel_retranscribe_note_recording,
            commands::list_meeting_templates,
            commands::save_meeting_template,
            commands::delete_meeting_template,
            commands::reset_builtin_template,
            commands::extract_sample_document_text,
            commands::distill_template_from_sample,
            commands::refine_meeting_template,
            commands::generate_meeting_summary,
            commands::cancel_meeting_summary,
            commands::list_writing_styles,
            commands::save_writing_style,
            commands::delete_writing_style,
            commands::reset_builtin_writing_style,
            commands::list_learned_preferences,
            commands::confirm_learned_preference,
            commands::delete_learned_preference,
            commands::clear_learned_preferences,
            commands::get_note_question_insights,
            commands::analyze_note_question_insights,
            commands::adopt_note_question_insights,
            commands::dismiss_note_question_insight,
            commands::list_note_revisions,
            commands::get_note_revision_detail,
            commands::restore_note_revision,
            commands::close_note_history_session,
            commands::get_app_info,
            commands::get_update_state,
            commands::check_for_updates,
            commands::download_update,
            commands::install_update_and_restart,
            commands::open_release_page,
        ])
        .build(tauri::generate_context!())
        .expect("error while building mote desktop application");

    app.run(|app_handle, event| match event {
        #[cfg(target_os = "macos")]
        RunEvent::Reopen {
            has_visible_windows,
            ..
        } => {
            if !has_visible_windows {
                shortcuts::open_main_window(app_handle, None);
            }
        }
        RunEvent::ExitRequested { .. } | RunEvent::Exit => {
            graceful_shutdown(app_handle);
        }
        _ => {}
    });
}
