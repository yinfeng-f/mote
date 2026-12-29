use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crossbeam_channel::{bounded, unbounded, Receiver, RecvTimeoutError, Sender};
use mote_core::config::{expand_tilde, AsrPreset, EmbeddingPreset};
use mote_core::local_asr::LocalAsrManager;
use mote_core::{
    detect_system_hardware, Embedder, GlobalConfig, HeuristicReranker, HistoryRecorder, IndexDb,
    LocalModelManager, LocalRerankerManager, RemoteHttpReranker, Reranker, SharedVectorCache,
    Vault, VaultWatcher,
};
use tauri::{AppHandle, Emitter, Manager};

use crate::audio::RecordingManager;
use crate::shortcuts::ShortcutRegistration;
use crate::updater::UpdateManager;

pub const DEFAULT_READ_POOL_SIZE: usize = 5;
const LOW_MEMORY_UNLOAD_THRESHOLD_GB: f64 = 4.0;
const RECORDING_RERANK_MIN_LOCAL_GB: f64 = 2.5;
#[allow(dead_code)]
const RECORDING_RERANK_HARD_FORBID_GB: f64 = 2.0;
const RECORDING_EMBEDDER_RELAY_THRESHOLD_GB: f64 = 4.0;
const IDLE_UNLOAD_ASR_FOR_RERANK_GB: f64 = 4.0;
const BACKFILL_NORMAL_DEBOUNCE: Duration = Duration::from_secs(4);
const BACKFILL_URGENT_DEBOUNCE: Duration = Duration::from_millis(500);
const BACKFILL_RECORDING_DEFER: Duration = Duration::from_secs(2);
const BACKFILL_MAX_BATCH: usize = 32;

/// 端侧三模型内存协调器（ASR > Reranker / Embedding）为「问笔记」生成的重排执行模式
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RerankExecutionMode {
    /// 未录音：本地 ONNX Reranker 全速运行（4 线程、粗排 Top-25、常规 60s 空闲卸载）
    LocalFullSpeed,
    /// 录音中且可用内存 ≥ 2.5GB：本地 ONNX Reranker 静音限流（2 线程、粗排 Top-15、用完即卸）
    LocalRecordingThrottled,
    /// 录音中且可用内存不足（< 2.0GB 绝对禁止，[2.0, 2.5) 录音安全缓冲带同样降级）：
    /// 禁止加载新本地 ONNX Reranker，无缝降级为云端 `/rerank`（若配置）或 `HeuristicReranker`
    DegradeToFallback,
    /// 非本地 ONNX 重排器（已配置云端 API 或启发式重排），直接执行不触发本地模型内存竞争
    NonLocalDirect,
}

/// 「问笔记」三模型协同调度决策结果（纯逻辑、无副作用，便于单元测试全覆盖）
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RerankExecutionPolicy {
    pub mode: RerankExecutionMode,
    /// 透传给 `RerankOptions.max_threads`
    pub max_threads: Option<usize>,
    /// 粗排宽召回上限（常态 25，录音限流 15）
    pub coarse_top_k: usize,
    /// 执行前是否先释放闲置本地 ASR（录音中严格恒为 `false`）
    pub unload_idle_asr_before: bool,
    /// 阶段接力：完成 `query_embedding` 与检索后、启动本地 Reranker 前是否先卸载 Embedder
    pub unload_embedder_before_rerank: bool,
    /// 重排结束后是否立刻调用 `reranker.force_unload()`（录音期不保活 60s）
    pub unload_reranker_after: bool,
}

/// 三模型端侧内存协调纯逻辑决策函数（红线：录音 / ASR 绝对优先）：
/// 1. 非本地 ONNX Reranker：直接执行，不触碰 ASR / Embedder；
/// 2. 未录音 + 本地 ONNX：全速（4 线程、Top-25、常规 60s 空闲卸载），若可用内存 < 4.0GB 先释放闲置 ASR；
/// 3. 录音中 + 本地 ONNX + 可用内存 ≥ 2.5GB：绝不碰 ASR；可用内存偏紧（< 4.0GB）时启用阶段接力先卸载 Embedder；
///    静音限流（2 线程、Top-15），且重排结束后立刻 `force_unload()` 不保活 60s；
/// 4. 录音中 + 本地 ONNX + 可用内存 < 2.5GB（含 < 2.0GB 硬禁止线与异常非有限值）：
///    禁止加载本地 ONNX，无缝降级为云端 API 或 `HeuristicReranker`，保障录音零抖动。
pub fn decide_rerank_execution_policy(
    is_recording: bool,
    available_mem_gb: f64,
    is_local_onnx: bool,
) -> RerankExecutionPolicy {
    if !is_local_onnx {
        return RerankExecutionPolicy {
            mode: RerankExecutionMode::NonLocalDirect,
            max_threads: None,
            coarse_top_k: 25,
            unload_idle_asr_before: false,
            unload_embedder_before_rerank: false,
            unload_reranker_after: false,
        };
    }

    let safe_mem_gb = if available_mem_gb.is_finite() && available_mem_gb >= 0.0 {
        available_mem_gb
    } else {
        0.0
    };

    if !is_recording {
        return RerankExecutionPolicy {
            mode: RerankExecutionMode::LocalFullSpeed,
            max_threads: Some(mote_core::hardware::recommended_onnx_threads()),
            coarse_top_k: 25,
            unload_idle_asr_before: safe_mem_gb < IDLE_UNLOAD_ASR_FOR_RERANK_GB,
            unload_embedder_before_rerank: false,
            unload_reranker_after: false,
        };
    }

    // 录音活跃期：绝不碰 ASR；仅当可用内存 >= 2.5GB 才允许静音限流跑本地 ONNX Reranker
    if safe_mem_gb >= RECORDING_RERANK_MIN_LOCAL_GB {
        RerankExecutionPolicy {
            mode: RerankExecutionMode::LocalRecordingThrottled,
            max_threads: Some(mote_core::hardware::recommended_recording_throttled_threads()),
            coarse_top_k: 15,
            unload_idle_asr_before: false,
            unload_embedder_before_rerank: safe_mem_gb < RECORDING_EMBEDDER_RELAY_THRESHOLD_GB,
            unload_reranker_after: true,
        }
    } else {
        // 包含 < 2.0GB 硬红线及 [2.0, 2.5)GB 安全缓冲带：禁止加载新本地 ONNX，无缝降级
        RerankExecutionPolicy {
            mode: RerankExecutionMode::DegradeToFallback,
            max_threads: None,
            coarse_top_k: 25,
            unload_idle_asr_before: false,
            unload_embedder_before_rerank: false,
            unload_reranker_after: false,
        }
    }
}

/// 录音低内存降级路由：优先回退到已配置的云端 `/rerank` API，否则降级至零内存占用的 `HeuristicReranker`
pub fn resolve_degraded_reranker(config: &GlobalConfig) -> Arc<dyn Reranker> {
    if let Some(remote) = RemoteHttpReranker::from_config_fields(config) {
        Arc::new(remote)
    } else {
        Arc::new(HeuristicReranker)
    }
}

/// 专用于高并发只读查询的 SQLite 只读连接池（借还式无队头阻塞对象池，WAL + `query_only = ON`）。
/// 任何连接归还瞬间即刻唤醒等待中的读请求，彻底消除固定槽位盲等造成的队头阻塞。
pub struct ReadPool {
    tx: Sender<IndexDb>,
    rx: Receiver<IndexDb>,
}

struct PooledConnGuard<'a> {
    tx: &'a Sender<IndexDb>,
    conn: Option<IndexDb>,
}

impl Drop for PooledConnGuard<'_> {
    fn drop(&mut self) {
        if let Some(conn) = self.conn.take() {
            let _ = self.tx.send(conn);
        }
    }
}

impl ReadPool {
    pub fn open(
        db_path: &Path,
        vector_cache: SharedVectorCache,
        pool_size: usize,
    ) -> Result<Self, String> {
        let count = pool_size.max(1);
        let (tx, rx) = bounded::<IndexDb>(count);
        for _ in 0..count {
            let db = IndexDb::open_read_only(db_path, vector_cache.clone())
                .map_err(|e| format!("打开只读索引连接失败: {}", e))?;
            tx.send(db)
                .map_err(|_| "初始化只读索引连接池失败".to_string())?;
        }
        Ok(Self { tx, rx })
    }

    pub fn with_conn<T, F>(&self, f: F) -> Result<T, String>
    where
        F: FnOnce(&IndexDb) -> Result<T, String>,
    {
        let conn = self
            .rx
            .recv()
            .map_err(|_| "只读索引连接池已关闭，请重试".to_string())?;
        let guard = PooledConnGuard {
            tx: &self.tx,
            conn: Some(conn),
        };
        let db = guard.conn.as_ref().expect("pooled conn must be present");
        f(db)
    }
}

/// 供后台任务零冷加载打开 Vault 的轻量共享句柄集合（全程复用全局单例模型、向量缓存与 Watcher 抑制表）。
#[derive(Clone)]
pub struct SharedVaultHandles {
    pub vault_path: PathBuf,
    pub config: GlobalConfig,
    pub embedder: Arc<dyn Embedder>,
    pub vector_cache: SharedVectorCache,
    pub suppressed_hashes: Arc<Mutex<HashMap<PathBuf, String>>>,
}

impl SharedVaultHandles {
    pub fn open_vault(&self) -> Result<Vault, String> {
        let mut vault = Vault::open_with_shared_state(
            &self.vault_path,
            Arc::clone(&self.embedder),
            self.vector_cache.clone(),
            self.config.active_topic_days,
            self.config.pinned_streams.clone(),
        )
        .map_err(|e| format!("打开共享 Vault 句柄失败: {}", e))?;
        vault.set_auto_organize_enabled(self.config.auto_organize_enabled);
        vault.set_suppressed_watcher_hashes(Arc::clone(&self.suppressed_hashes));
        Ok(vault)
    }
}

/// 常驻后台 Embedding 回填 Worker：
/// 持久复用单一 `Vault` / SQLite 连接，按笔记维护双速尾部静默防抖（普通编辑 4s / 紧急收敛 500ms），
/// 并在会议录音活跃期自动礼让非紧急回填；仅当自动归类真实改写磁盘元数据时才通知前端刷新。
enum BackfillMsg {
    Enqueue {
        note_id: String,
        note_path: String,
        urgent: bool,
    },
    Reset(SharedVaultHandles),
    Shutdown,
}

#[derive(Debug, Clone)]
struct PendingBackfillEntry {
    note_path: String,
    deadline: Instant,
    urgent: bool,
}

fn schedule_backfill_entry(
    pending: &mut HashMap<String, PendingBackfillEntry>,
    note_id: String,
    note_path: String,
    urgent: bool,
    now: Instant,
) {
    if urgent {
        let urgent_deadline = now + BACKFILL_URGENT_DEBOUNCE;
        pending
            .entry(note_id)
            .and_modify(|entry| {
                entry.note_path = note_path.clone();
                entry.deadline = entry.deadline.min(urgent_deadline);
                entry.urgent = true;
            })
            .or_insert(PendingBackfillEntry {
                note_path,
                deadline: urgent_deadline,
                urgent: true,
            });
    } else {
        let normal_deadline = now + BACKFILL_NORMAL_DEBOUNCE;
        pending.insert(
            note_id,
            PendingBackfillEntry {
                note_path,
                deadline: normal_deadline,
                urgent: false,
            },
        );
    }
}

fn take_ready_backfill_batch(
    pending: &mut HashMap<String, PendingBackfillEntry>,
    now: Instant,
    is_recording_busy: bool,
    max_batch: usize,
) -> Vec<(String, String)> {
    let mut ready: Vec<(Instant, String)> = Vec::new();
    for (note_id, entry) in pending.iter_mut() {
        if entry.deadline <= now {
            if is_recording_busy && !entry.urgent {
                entry.deadline = now + BACKFILL_RECORDING_DEFER;
            } else {
                ready.push((entry.deadline, note_id.clone()));
            }
        }
    }
    if ready.is_empty() {
        return Vec::new();
    }
    ready.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    ready.truncate(max_batch.max(1));
    ready
        .into_iter()
        .filter_map(|(_, id)| pending.remove(&id).map(|entry| (id, entry.note_path)))
        .collect()
}

pub struct EmbeddingBackfillWorker {
    tx: Mutex<Option<Sender<BackfillMsg>>>,
    handle: Mutex<Option<JoinHandle<()>>>,
}

impl EmbeddingBackfillWorker {
    pub fn spawn(
        app: AppHandle,
        initial_handles: SharedVaultHandles,
        recording: Arc<RecordingManager>,
    ) -> Self {
        let (tx, rx) = unbounded::<BackfillMsg>();
        let join = thread::Builder::new()
            .name("mote-embed-backfill".to_string())
            .spawn(move || run_backfill_loop(app, initial_handles, recording, rx))
            .ok();
        Self {
            tx: Mutex::new(Some(tx)),
            handle: Mutex::new(join),
        }
    }

    pub fn enqueue(&self, note_id: String, note_path: String) {
        self.enqueue_with_urgency(note_id, note_path, false);
    }

    pub fn enqueue_urgent(&self, note_id: String, note_path: String) {
        self.enqueue_with_urgency(note_id, note_path, true);
    }

    fn enqueue_with_urgency(&self, note_id: String, note_path: String, urgent: bool) {
        if let Ok(guard) = self.tx.lock() {
            if let Some(tx) = guard.as_ref() {
                let _ = tx.send(BackfillMsg::Enqueue {
                    note_id,
                    note_path,
                    urgent,
                });
            }
        }
    }

    pub fn reset(&self, new_handles: SharedVaultHandles) {
        if let Ok(guard) = self.tx.lock() {
            if let Some(tx) = guard.as_ref() {
                let _ = tx.send(BackfillMsg::Reset(new_handles));
            }
        }
    }

    pub fn shutdown(&self) {
        if let Ok(mut guard) = self.tx.lock() {
            if let Some(tx) = guard.take() {
                let _ = tx.send(BackfillMsg::Shutdown);
            }
        }
        if let Ok(mut guard) = self.handle.lock() {
            if let Some(h) = guard.take() {
                let _ = h.join();
            }
        }
    }
}

impl Drop for EmbeddingBackfillWorker {
    fn drop(&mut self) {
        self.shutdown();
    }
}

enum BackfillControl {
    Continue,
    Reset,
    Shutdown,
}

fn apply_backfill_msg(
    msg: BackfillMsg,
    pending: &mut HashMap<String, PendingBackfillEntry>,
    cached_vault: &mut Option<Vault>,
    handles: &mut SharedVaultHandles,
) -> BackfillControl {
    match msg {
        BackfillMsg::Enqueue {
            note_id,
            note_path,
            urgent,
        } => {
            schedule_backfill_entry(pending, note_id, note_path, urgent, Instant::now());
            BackfillControl::Continue
        }
        BackfillMsg::Reset(new_handles) => {
            pending.clear();
            *cached_vault = None;
            *handles = new_handles;
            BackfillControl::Reset
        }
        BackfillMsg::Shutdown => BackfillControl::Shutdown,
    }
}

fn run_backfill_loop(
    app: AppHandle,
    mut handles: SharedVaultHandles,
    recording: Arc<RecordingManager>,
    rx: Receiver<BackfillMsg>,
) {
    let mut cached_vault: Option<Vault> = None;
    let mut pending: HashMap<String, PendingBackfillEntry> = HashMap::new();

    loop {
        let next_deadline = pending.values().map(|entry| entry.deadline).min();
        let recv_res = match next_deadline {
            None => match rx.recv() {
                Ok(msg) => Ok(msg),
                Err(_) => break,
            },
            Some(earliest) => {
                let now = Instant::now();
                if earliest <= now {
                    Err(RecvTimeoutError::Timeout)
                } else {
                    rx.recv_timeout(earliest - now)
                }
            }
        };

        let mut should_exit = false;
        match recv_res {
            Ok(msg) => {
                if matches!(
                    apply_backfill_msg(msg, &mut pending, &mut cached_vault, &mut handles),
                    BackfillControl::Shutdown
                ) {
                    should_exit = true;
                }
            }
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => break,
        }

        if !should_exit {
            while let Ok(msg) = rx.try_recv() {
                if matches!(
                    apply_backfill_msg(msg, &mut pending, &mut cached_vault, &mut handles),
                    BackfillControl::Shutdown
                ) {
                    should_exit = true;
                    break;
                }
            }
        }

        if should_exit {
            break;
        }

        let batch = take_ready_backfill_batch(
            &mut pending,
            Instant::now(),
            recording.is_busy(),
            BACKFILL_MAX_BATCH,
        );
        if batch.is_empty() {
            continue;
        }

        if cached_vault.is_none() {
            match handles.open_vault() {
                Ok(v) => cached_vault = Some(v),
                Err(err) => {
                    eprintln!("[mote-desktop] 回填 worker 打开共享 Vault 失败: {}", err);
                    continue;
                }
            }
        }

        let mut changed_paths = Vec::new();
        let mut last_note_id: Option<String> = None;
        let mut aborted_by_reset = false;

        for (note_id, note_path) in batch {
            // 每篇执行前快速检查控制消息：Shutdown 立刻退出不唤醒 ONNX，Reset 立刻丢弃旧库批次，
            // 若该 note_id 刚被新编辑重新入队则让位给最新防抖条目
            while let Ok(msg) = rx.try_recv() {
                match apply_backfill_msg(msg, &mut pending, &mut cached_vault, &mut handles) {
                    BackfillControl::Continue => {}
                    BackfillControl::Reset => {
                        aborted_by_reset = true;
                        break;
                    }
                    BackfillControl::Shutdown => {
                        should_exit = true;
                        break;
                    }
                }
            }
            if should_exit || aborted_by_reset {
                break;
            }
            if pending.contains_key(&note_id) {
                continue;
            }

            let Some(vault) = cached_vault.as_ref() else {
                break;
            };

            match vault.backfill_note_embedding_detailed(&note_id) {
                Ok(outcome) => {
                    if outcome.metadata_changed {
                        changed_paths.push(note_path);
                        last_note_id = Some(note_id);
                    }
                }
                Err(err) => {
                    eprintln!(
                        "[mote-desktop] 后台补算笔记 {} 向量失败: {}",
                        note_id, err
                    );
                }
            }
        }

        if !should_exit && !aborted_by_reset && !changed_paths.is_empty() {
            let single_id = if changed_paths.len() == 1 {
                last_note_id.as_deref()
            } else {
                None
            };
            emit_vault_changed(&app, changed_paths, single_id);
        }

        if should_exit {
            break;
        }
    }
}

/// 统一打开 Vault、只读连接池与共享 Watcher 的打包结果。
pub struct OpenedVaultBundle {
    pub vault_path: PathBuf,
    pub vault: Vault,
    pub embedder: Arc<dyn Embedder>,
    pub vector_cache: SharedVectorCache,
    pub read_pool: Arc<ReadPool>,
    pub watcher: Option<VaultWatcher>,
}

/// 原子聚合的顶层共享只读资源，彻底消除多把独立 RwLock 在热替换时的读写撕裂窗口
pub struct SharedResources {
    pub vault_path: PathBuf,
    pub config: GlobalConfig,
    pub embedder: Arc<dyn Embedder>,
    pub reranker: Arc<dyn Reranker>,
    pub vector_cache: SharedVectorCache,
    pub read_pool: Arc<ReadPool>,
}

pub struct VaultRuntime {
    pub vault_path: PathBuf,
    pub vault: Vault,
    pub config: GlobalConfig,
    pub watcher: Option<VaultWatcher>,
    pub shortcuts: ShortcutRegistration,
}

pub struct AppState {
    pub runtime: Arc<Mutex<VaultRuntime>>,
    pub shared: RwLock<SharedResources>,
    pub suppressed_hashes: Arc<Mutex<HashMap<PathBuf, String>>>,
    pub watcher_active: AtomicBool,
    pub recording: Arc<RecordingManager>,
    pub asr_manager: Mutex<Arc<LocalAsrManager>>,
    pub retranscribe_cancels: Arc<Mutex<HashMap<String, Arc<AtomicBool>>>>,
    pub summary_cancels: Arc<Mutex<HashMap<String, Arc<AtomicBool>>>>,
    pub reindex_generation: Arc<AtomicU64>,
    pub reindex_cancel: Mutex<Arc<AtomicBool>>,
    pub chunk_backfill_cancel: Arc<AtomicBool>,
    pub backfill_worker: EmbeddingBackfillWorker,
    pub history: HistoryRecorder,
    pub updater: Arc<UpdateManager>,
}

impl AppState {
    pub fn snapshot_vault_and_config(&self) -> Result<(PathBuf, GlobalConfig), String> {
        let guard = self
            .shared
            .read()
            .map_err(|_| "应用共享状态锁异常，请重试".to_string())?;
        Ok((guard.vault_path.clone(), guard.config.clone()))
    }

    pub fn update_config_snapshot(&self, vault_path: PathBuf, config: GlobalConfig) {
        if let Ok(mut guard) = self.shared.write() {
            guard.vault_path = vault_path;
            guard.config = config;
        }
    }

    pub fn embedder(&self) -> Result<Arc<dyn Embedder>, String> {
        let guard = self
            .shared
            .read()
            .map_err(|_| "嵌入模型状态锁异常，请重试".to_string())?;
        Ok(Arc::clone(&guard.embedder))
    }

    pub fn reranker(&self) -> Result<Arc<dyn Reranker>, String> {
        let guard = self
            .shared
            .read()
            .map_err(|_| "重排模型状态锁异常，请重试".to_string())?;
        Ok(Arc::clone(&guard.reranker))
    }

    pub fn refresh_reranker(&self, config: &GlobalConfig) {
        let new_reranker = build_shared_reranker(config);
        let old = if let Ok(mut guard) = self.shared.write() {
            let prev = Arc::clone(&guard.reranker);
            guard.reranker = new_reranker;
            Some(prev)
        } else {
            None
        };
        if let Some(prev) = old {
            prev.force_unload();
        }
    }

    #[allow(dead_code)]
    pub fn vector_cache(&self) -> Result<SharedVectorCache, String> {
        let guard = self
            .shared
            .read()
            .map_err(|_| "向量缓存状态锁异常，请重试".to_string())?;
        Ok(guard.vector_cache.clone())
    }

    pub fn read_pool(&self) -> Result<Arc<ReadPool>, String> {
        let guard = self
            .shared
            .read()
            .map_err(|_| "只读连接池状态锁异常，请重试".to_string())?;
        Ok(Arc::clone(&guard.read_pool))
    }

    /// 单次读锁一次性获取完全一致的 (vault_path, config, embedder, read_pool) 快照
    pub fn snapshot_read_context(
        &self,
    ) -> Result<(PathBuf, GlobalConfig, Arc<dyn Embedder>, Arc<ReadPool>), String> {
        let guard = self
            .shared
            .read()
            .map_err(|_| "应用共享状态锁异常，请重试".to_string())?;
        Ok((
            guard.vault_path.clone(),
            guard.config.clone(),
            Arc::clone(&guard.embedder),
            Arc::clone(&guard.read_pool),
        ))
    }

    /// 单次读锁一次性获取问答/录音协调所需的完整只读快照（含 `reranker`）
    pub fn snapshot_ask_context(
        &self,
    ) -> Result<
        (
            PathBuf,
            GlobalConfig,
            Arc<dyn Embedder>,
            Arc<dyn Reranker>,
            Arc<ReadPool>,
        ),
        String,
    > {
        let guard = self
            .shared
            .read()
            .map_err(|_| "应用共享状态锁异常，请重试".to_string())?;
        Ok((
            guard.vault_path.clone(),
            guard.config.clone(),
            Arc::clone(&guard.embedder),
            Arc::clone(&guard.reranker),
            Arc::clone(&guard.read_pool),
        ))
    }

    pub fn suppressed_hashes(&self) -> Arc<Mutex<HashMap<PathBuf, String>>> {
        Arc::clone(&self.suppressed_hashes)
    }

    pub fn clear_suppressed_hashes(&self) {
        if let Ok(mut guard) = self.suppressed_hashes.lock() {
            guard.clear();
        }
    }

    pub fn set_watcher_active(&self, active: bool) {
        self.watcher_active.store(active, Ordering::SeqCst);
    }

    pub fn is_watcher_active(&self) -> bool {
        self.watcher_active.load(Ordering::SeqCst)
    }

    pub fn snapshot_shared_vault_handles(&self) -> Result<SharedVaultHandles, String> {
        let guard = self
            .shared
            .read()
            .map_err(|_| "应用共享状态锁异常，请重试".to_string())?;
        Ok(SharedVaultHandles {
            vault_path: guard.vault_path.clone(),
            config: guard.config.clone(),
            embedder: Arc::clone(&guard.embedder),
            vector_cache: guard.vector_cache.clone(),
            suppressed_hashes: Arc::clone(&self.suppressed_hashes),
        })
    }

    /// 单次写锁原子替换 `vault_path`、`config`、`embedder`、`vector_cache`、`read_pool`，
    /// 彻底杜绝多锁交替替换时的中间撕裂态；并在锁外卸载旧 ONNX 权重与重置回填 worker。
    pub fn replace_shared_resources(
        &self,
        vault_path: PathBuf,
        config: GlobalConfig,
        new_embedder: Arc<dyn Embedder>,
        new_vector_cache: SharedVectorCache,
        new_read_pool: Arc<ReadPool>,
    ) {
        let old_embedder = {
            if let Ok(mut guard) = self.shared.write() {
                let prev = if !Arc::ptr_eq(&guard.embedder, &new_embedder) {
                    Some(Arc::clone(&guard.embedder))
                } else {
                    None
                };
                guard.vault_path = vault_path.clone();
                guard.config = config.clone();
                guard.embedder = Arc::clone(&new_embedder);
                guard.vector_cache = new_vector_cache.clone();
                guard.read_pool = new_read_pool;
                prev
            } else {
                None
            }
        };

        self.backfill_worker.reset(SharedVaultHandles {
            vault_path,
            config,
            embedder: new_embedder,
            vector_cache: new_vector_cache,
            suppressed_hashes: Arc::clone(&self.suppressed_hashes),
        });

        if let Some(prev) = old_embedder {
            prev.force_unload();
        }
    }

    /// 发起新一代全库重算：立刻置位取消上一代令牌，并返回 `(new_generation, new_cancel_token)`
    pub fn begin_reindex(&self) -> (u64, Arc<AtomicBool>) {
        let new_cancel = Arc::new(AtomicBool::new(false));
        if let Ok(mut guard) = self.reindex_cancel.lock() {
            guard.store(true, Ordering::SeqCst);
            *guard = Arc::clone(&new_cancel);
        }
        let gen = self.reindex_generation.fetch_add(1, Ordering::SeqCst) + 1;
        (gen, new_cancel)
    }

    /// 主动取消当前进行中的后台重算任务（应用退出等场景）
    pub fn cancel_active_reindex(&self) {
        if let Ok(guard) = self.reindex_cancel.lock() {
            guard.store(true, Ordering::SeqCst);
        }
        self.reindex_generation.fetch_add(1, Ordering::SeqCst);
    }

    /// 主动取消启动后的后台长文子块增量补算任务（应用退出/切库等场景）
    pub fn cancel_chunk_backfill(&self) {
        self.chunk_backfill_cancel.store(true, Ordering::SeqCst);
    }

    pub fn enqueue_embedding_backfill(&self, note_id: String, note_path: String) {
        self.backfill_worker.enqueue(note_id, note_path);
    }

    pub fn enqueue_embedding_backfill_urgent(&self, note_id: String, note_path: String) {
        self.backfill_worker.enqueue_urgent(note_id, note_path);
    }

    pub fn asr_manager(&self) -> Result<Arc<LocalAsrManager>, String> {
        let guard = self
            .asr_manager
            .lock()
            .map_err(|_| "ASR 状态锁异常，请重试".to_string())?;
        Ok(Arc::clone(&guard))
    }

    pub fn register_retranscribe_cancel(&self, key: String) -> Arc<AtomicBool> {
        let flag = Arc::new(AtomicBool::new(false));
        if let Ok(mut map) = self.retranscribe_cancels.lock() {
            if let Some(prev) = map.insert(key, Arc::clone(&flag)) {
                prev.store(true, Ordering::Release);
            }
        }
        flag
    }

    pub fn cancel_retranscribe(&self, key: &str) -> bool {
        if let Ok(map) = self.retranscribe_cancels.lock() {
            if let Some(flag) = map.get(key) {
                flag.store(true, Ordering::Release);
                return true;
            }
        }
        false
    }

    pub fn register_summary_cancel(&self, request_id: String) -> Arc<AtomicBool> {
        let flag = Arc::new(AtomicBool::new(false));
        if let Ok(mut map) = self.summary_cancels.lock() {
            if let Some(prev) = map.insert(request_id, Arc::clone(&flag)) {
                prev.store(true, Ordering::Release);
            }
        }
        flag
    }

    pub fn cancel_summary(&self, request_id: &str) -> bool {
        if let Ok(map) = self.summary_cancels.lock() {
            if let Some(flag) = map.get(request_id) {
                flag.store(true, Ordering::Release);
                return true;
            }
        }
        false
    }

    pub fn refresh_asr_manager(&self, config: &GlobalConfig) {
        let old = if let Ok(mut guard) = self.asr_manager.lock() {
            let prev = Arc::clone(&guard);
            *guard = Arc::new(LocalAsrManager::from_config(config));
            Some(prev)
        } else {
            None
        };
        if let Some(prev) = old {
            prev.force_unload();
        }
    }

    pub fn is_recording_active(&self) -> bool {
        self.recording.is_busy()
    }

    /// 端侧模型内存协调器（Embedding 重算方向）：
    /// 批量重算本地 ONNX Embedding 前，若当前未在录音，主动释放闲置本地 ASR 模型内存。
    pub fn maybe_unload_asr_for_local_reindex(
        &self,
        target_preset: &EmbeddingPreset,
        is_remote_embedding: bool,
    ) {
        if is_remote_embedding || matches!(target_preset, EmbeddingPreset::LexicalOnly) {
            return;
        }
        if self.is_recording_active() {
            return;
        }
        if let Ok(asr) = self.asr_manager() {
            asr.force_unload();
            eprintln!(
                "[mote-desktop] 批量重算本地 ONNX Embedding ({:?}) 前已释放闲置 ASR 模型内存",
                target_preset
            );
        }
    }
}

pub fn should_unload_models_for_local_asr(
    target_preset: AsrPreset,
    available_mem_gb: f64,
) -> bool {
    if !matches!(
        target_preset,
        AsrPreset::SenseVoiceSmallInt8 | AsrPreset::FunAsrNano2512Int8
    ) {
        return false;
    }
    let safe_mem_gb = if available_mem_gb.is_finite() && available_mem_gb >= 0.0 {
        available_mem_gb
    } else {
        0.0
    };
    safe_mem_gb < LOW_MEMORY_UNLOAD_THRESHOLD_GB
}

pub fn maybe_unload_embedder_for_local_asr_with(
    vault_path: &Path,
    embedder: &Arc<dyn Embedder>,
    reranker: &Arc<dyn Reranker>,
    target_preset: AsrPreset,
) {
    if !matches!(
        target_preset,
        AsrPreset::SenseVoiceSmallInt8 | AsrPreset::FunAsrNano2512Int8
    ) {
        return;
    }
    let hw = detect_system_hardware(vault_path);
    if should_unload_models_for_local_asr(target_preset, hw.available_memory_gb) {
        embedder.force_unload();
        reranker.force_unload();
        eprintln!(
            "[mote-desktop] 可用内存 {:.2} GB < {:.1} GB，启动本地 ASR ({:?}) 前已主动释放 ONNX Embedding 与闲置 Reranker 内存",
            hw.available_memory_gb, LOW_MEMORY_UNLOAD_THRESHOLD_GB, target_preset
        );
    }
}

pub fn build_shared_embedder(config: &GlobalConfig) -> Arc<dyn Embedder> {
    LocalModelManager::from_config(config).build_shared_embedder(config)
}

pub fn build_shared_reranker(config: &GlobalConfig) -> Arc<dyn Reranker> {
    LocalRerankerManager::from_config(config).build_shared_reranker(config)
}

/// 最小权限原则：仅授权当前 Vault 的 `assets/` 与 `.mote/recordings/` 供 WebView 媒体加载，
/// 绝不暴露整个 Vault 目录或 `.mote/index.db` / `taxonomy.json`。
pub fn allow_vault_asset_scope(app: &AppHandle, vault_path: &Path) {
    let scope = app.asset_protocol_scope();
    let assets_dir = vault_path.join("assets");
    let _ = std::fs::create_dir_all(&assets_dir);
    let _ = scope.allow_directory(&assets_dir, true);

    let recordings_dir = vault_path.join(".mote").join("recordings");
    let _ = std::fs::create_dir_all(&recordings_dir);
    let _ = scope.allow_directory(&recordings_dir, true);
}

pub fn emit_vault_changed(app: &AppHandle, paths: Vec<String>, note_id: Option<&str>) {
    let payload = match note_id {
        Some(id) => serde_json::json!({ "paths": paths, "note_id": id }),
        None => serde_json::json!({ "paths": paths }),
    };
    let _ = app.emit("vault-changed", payload);
}

pub fn start_vault_watcher_shared(
    app: &AppHandle,
    vault_path: &Path,
    config: &GlobalConfig,
    embedder: Arc<dyn Embedder>,
    vector_cache: SharedVectorCache,
    suppressed_hashes: Arc<Mutex<HashMap<PathBuf, String>>>,
) -> Option<VaultWatcher> {
    let handle = app.clone();
    match VaultWatcher::start_default_with_shared(
        vault_path,
        embedder,
        vector_cache,
        config.active_topic_days,
        config.pinned_streams.clone(),
        suppressed_hashes,
        move |event| {
            let paths: Vec<String> = event
                .changed_paths
                .into_iter()
                .map(|p| p.to_string_lossy().to_string())
                .collect();
            let payload = serde_json::json!({
                "paths": paths,
                "synced_count": event.synced_count,
            });
            let _ = handle.emit("vault-changed", payload);
        },
    ) {
        Ok(w) => Some(w),
        Err(err) => {
            eprintln!("[mote-desktop] VaultWatcher 启动失败: {}", err);
            None
        }
    }
}

pub fn open_vault_bundle(
    app: &AppHandle,
    config: &GlobalConfig,
    existing_embedder: Option<Arc<dyn Embedder>>,
    suppressed_hashes: Arc<Mutex<HashMap<PathBuf, String>>>,
) -> Result<OpenedVaultBundle, String> {
    let resolved = expand_tilde(&config.vault_path);
    let mut resolved_cfg = config.clone();
    resolved_cfg.vault_path = resolved.clone();

    let embedder = existing_embedder.unwrap_or_else(|| build_shared_embedder(&resolved_cfg));
    let mut vault = Vault::open_with_shared_embedder(
        &resolved,
        Arc::clone(&embedder),
        resolved_cfg.active_topic_days,
        resolved_cfg.pinned_streams.clone(),
    )
    .map_err(|e| format!("打开 Vault 失败: {}", e))?;

    let vector_cache = vault.vector_cache();
    vault.set_auto_organize_enabled(resolved_cfg.auto_organize_enabled);
    vault.set_suppressed_watcher_hashes(Arc::clone(&suppressed_hashes));

    let read_pool = Arc::new(ReadPool::open(
        &vault.index_db_path(),
        vector_cache.clone(),
        DEFAULT_READ_POOL_SIZE,
    )?);

    allow_vault_asset_scope(app, &resolved);
    let watcher = start_vault_watcher_shared(
        app,
        &resolved,
        &resolved_cfg,
        Arc::clone(&embedder),
        vector_cache.clone(),
        suppressed_hashes,
    );

    Ok(OpenedVaultBundle {
        vault_path: resolved,
        vault,
        embedder,
        vector_cache,
        read_pool,
        watcher,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use mote_core::{CreateNoteInput, StreamQuery};

    #[test]
    fn read_pool_supports_concurrent_queries_and_avoids_head_of_line_blocking() {
        let dir = std::env::temp_dir().join(format!(
            "mote_tauri_read_pool_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let vault = Vault::init(&dir).unwrap();
        let created = vault
            .create_note(CreateNoteInput {
                body: "测试只读连接池并发读取 #架构".into(),
                ..Default::default()
            })
            .unwrap();

        // 2 个连接：一个被慢查询占用 200ms，其余短查询必须立即通过另一个空闲连接完成（无队头阻塞）
        let pool = Arc::new(
            ReadPool::open(&vault.index_db_path(), vault.vector_cache(), 2).unwrap(),
        );
        let embedder = vault.embedder();
        let note_id = created.meta.id.clone();

        let (entered_tx, entered_rx) = bounded::<()>(1);
        let slow_pool = Arc::clone(&pool);
        let slow_handle = std::thread::spawn(move || {
            slow_pool
                .with_conn(|_db| {
                    let _ = entered_tx.send(());
                    std::thread::sleep(Duration::from_millis(180));
                    Ok(())
                })
                .unwrap();
        });
        entered_rx.recv().unwrap();

        let fast_start = Instant::now();
        let mut fast_handles = Vec::new();
        for _ in 0..4 {
            let pool_c = Arc::clone(&pool);
            let emb_c = Arc::clone(&embedder);
            let id_c = note_id.clone();
            fast_handles.push(std::thread::spawn(move || {
                let page = pool_c
                    .with_conn(|db| {
                        db.list_stream(&StreamQuery::default(), emb_c.as_ref())
                            .map_err(|e| e.to_string())
                    })
                    .unwrap();
                assert_eq!(page.items.len(), 1);
                assert_eq!(page.items[0].note.id, id_c);

                let ts = pool_c
                    .with_conn(|db| db.get_note_created_at(&id_c).map_err(|e| e.to_string()))
                    .unwrap();
                assert!(ts.is_some());
            }));
        }
        for h in fast_handles {
            h.join().unwrap();
        }
        // 所有 4 个短查询应远早于 180ms 慢查询结束（无单槽队头阻塞）
        assert!(
            fast_start.elapsed() < Duration::from_millis(150),
            "fast queries should not wait on slow slot: {:?}",
            fast_start.elapsed()
        );
        slow_handle.join().unwrap();

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn read_pool_recovers_connection_after_closure_panic() {
        let dir = std::env::temp_dir().join(format!(
            "mote_tauri_read_pool_panic_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let vault = Vault::init(&dir).unwrap();
        let pool = ReadPool::open(&vault.index_db_path(), vault.vector_cache(), 1).unwrap();

        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = pool.with_conn(|_db| -> Result<(), String> {
                panic!("simulated query panic");
            });
        }));
        assert!(res.is_err());

        // 连接必须通过 RAII Guard 归还，后续查询不能永久死锁
        let ok = pool
            .with_conn(|db| db.get_note_created_at("nonexistent").map_err(|e| e.to_string()))
            .unwrap();
        assert!(ok.is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rerank_policy_idle_full_speed_and_low_memory_unloads_asr() {
        // 场景 1a：未录音 + 内存充足（>= 4.0GB）-> 全速 P-core 线程、Top-25、不卸载 ASR、不提前卸 Reranker
        let full_threads = mote_core::hardware::recommended_onnx_threads();
        let ample = decide_rerank_execution_policy(false, 6.5, true);
        assert_eq!(ample.mode, RerankExecutionMode::LocalFullSpeed);
        assert_eq!(ample.max_threads, Some(full_threads));
        assert_eq!(ample.coarse_top_k, 25);
        assert!(!ample.unload_idle_asr_before);
        assert!(!ample.unload_embedder_before_rerank);
        assert!(!ample.unload_reranker_after);

        // 边界：恰好 4.0GB 视为充足
        let boundary_ample = decide_rerank_execution_policy(false, 4.0, true);
        assert_eq!(boundary_ample.mode, RerankExecutionMode::LocalFullSpeed);
        assert!(!boundary_ample.unload_idle_asr_before);

        // 场景 1b：未录音 + 内存偏低（< 4.0GB）-> 依然全速，但先释放闲置 ASR
        let low = decide_rerank_execution_policy(false, 3.99, true);
        assert_eq!(low.mode, RerankExecutionMode::LocalFullSpeed);
        assert_eq!(low.max_threads, Some(full_threads));
        assert_eq!(low.coarse_top_k, 25);
        assert!(low.unload_idle_asr_before);
        assert!(!low.unload_embedder_before_rerank);
        assert!(!low.unload_reranker_after);
    }

    #[test]
    fn rerank_policy_recording_throttled_and_stage_relay() {
        // 场景 2a：录音中 + 恰好 2.5GB -> 绝不碰 ASR，阶段接力先卸 Embedder，限流线程 Top-15，用完即卸
        let throttled_threads = mote_core::hardware::recommended_recording_throttled_threads();
        let tight = decide_rerank_execution_policy(true, 2.5, true);
        assert_eq!(tight.mode, RerankExecutionMode::LocalRecordingThrottled);
        assert_eq!(tight.max_threads, Some(throttled_threads));
        assert_eq!(tight.coarse_top_k, 15);
        assert!(!tight.unload_idle_asr_before);
        assert!(tight.unload_embedder_before_rerank);
        assert!(tight.unload_reranker_after);

        // 场景 2b：录音中 + 3.99GB -> 仍属内存偏紧，启用阶段接力
        let mid = decide_rerank_execution_policy(true, 3.99, true);
        assert_eq!(mid.mode, RerankExecutionMode::LocalRecordingThrottled);
        assert!(mid.unload_embedder_before_rerank);
        assert!(mid.unload_reranker_after);
        assert!(!mid.unload_idle_asr_before);

        // 场景 2c：录音中 + 内存充裕（>= 4.0GB）-> 绝不碰 ASR，静音限流线程 Top-15，用完仍立刻卸载（录音期不保活 60s）
        let roomy = decide_rerank_execution_policy(true, 8.0, true);
        assert_eq!(roomy.mode, RerankExecutionMode::LocalRecordingThrottled);
        assert_eq!(roomy.max_threads, Some(throttled_threads));
        assert_eq!(roomy.coarse_top_k, 15);
        assert!(!roomy.unload_idle_asr_before);
        assert!(!roomy.unload_embedder_before_rerank);
        assert!(roomy.unload_reranker_after);
    }

    #[test]
    fn rerank_policy_recording_low_memory_degrades_safely() {
        // 场景 3a：录音中 + < 2.0GB -> 禁止加载本地 ONNX，无缝降级，绝不碰 ASR
        for mem in [0.0, 1.2, 1.99] {
            let p = decide_rerank_execution_policy(true, mem, true);
            assert_eq!(p.mode, RerankExecutionMode::DegradeToFallback);
            assert_eq!(p.max_threads, None);
            assert_eq!(p.coarse_top_k, 25);
            assert!(!p.unload_idle_asr_before);
            assert!(!p.unload_embedder_before_rerank);
            assert!(!p.unload_reranker_after);
        }

        // 场景 3b：录音中 + [2.0, 2.5)GB 缓冲带 -> 保守降级，保障录音零抖动
        for mem in [2.0, 2.25, 2.49] {
            let p = decide_rerank_execution_policy(true, mem, true);
            assert_eq!(p.mode, RerankExecutionMode::DegradeToFallback);
            assert!(!p.unload_idle_asr_before);
        }

        // 异常值（NaN / 负值）按 0GB 保守降级
        for bad in [f64::NAN, f64::NEG_INFINITY, -1.0] {
            let p = decide_rerank_execution_policy(true, bad, true);
            assert_eq!(p.mode, RerankExecutionMode::DegradeToFallback);
            assert!(!p.unload_idle_asr_before);
        }
    }

    #[test]
    fn rerank_policy_non_local_reranker_runs_directly_without_unloads() {
        for (rec, mem) in [(false, 1.0), (false, 16.0), (true, 0.5), (true, 8.0)] {
            let p = decide_rerank_execution_policy(rec, mem, false);
            assert_eq!(p.mode, RerankExecutionMode::NonLocalDirect);
            assert_eq!(p.max_threads, None);
            assert_eq!(p.coarse_top_k, 25);
            assert!(!p.unload_idle_asr_before);
            assert!(!p.unload_embedder_before_rerank);
            assert!(!p.unload_reranker_after);
        }
    }

    #[test]
    fn degraded_reranker_prefers_configured_remote_api_else_heuristic() {
        let default_cfg = GlobalConfig::default();
        let fallback_heuristic = resolve_degraded_reranker(&default_cfg);
        assert!(!fallback_heuristic.is_remote());
        assert!(!fallback_heuristic.is_local_onnx());
        assert_eq!(fallback_heuristic.model_id(), HeuristicReranker::MODEL_ID);

        let mut cfg_with_remote = GlobalConfig::default();
        cfg_with_remote.reranker_api_base_url = Some("https://api.example.com/v1".into());
        cfg_with_remote.reranker_api_model = Some("bge-reranker-v2-m3".into());
        cfg_with_remote.reranker_api_key = Some("sk-test".into());
        let fallback_remote = resolve_degraded_reranker(&cfg_with_remote);
        assert!(fallback_remote.is_remote());
        assert!(!fallback_remote.is_local_onnx());
        assert_eq!(fallback_remote.model_id(), "remote-rerank:bge-reranker-v2-m3");
    }

    #[test]
    fn local_asr_unload_gate_protects_low_memory_devices() {
        assert!(should_unload_models_for_local_asr(
            AsrPreset::SenseVoiceSmallInt8,
            3.5
        ));
        assert!(should_unload_models_for_local_asr(
            AsrPreset::FunAsrNano2512Int8,
            f64::NAN
        ));
        assert!(!should_unload_models_for_local_asr(
            AsrPreset::SenseVoiceSmallInt8,
            4.0
        ));
        assert!(!should_unload_models_for_local_asr(
            AsrPreset::RemoteApi,
            1.0
        ));
        assert!(!should_unload_models_for_local_asr(
            AsrPreset::Disabled,
            1.0
        ));
    }

    #[test]
    fn backfill_scheduler_trailing_debounce_and_urgent_tightening() {
        let mut pending = HashMap::new();
        let t0 = Instant::now();

        // 1. 普通编辑：推后到 t0 + 4s
        schedule_backfill_entry(
            &mut pending,
            "note-a".into(),
            "/tmp/note-a.md".into(),
            false,
            t0,
        );
        assert_eq!(pending["note-a"].deadline, t0 + BACKFILL_NORMAL_DEBOUNCE);
        assert!(!pending["note-a"].urgent);

        // 2. 连续打字 2s 后再保存：deadline 推后至 t0 + 6s（持续静默防抖）
        let t1 = t0 + Duration::from_secs(2);
        schedule_backfill_entry(
            &mut pending,
            "note-a".into(),
            "/tmp/note-a.md".into(),
            false,
            t1,
        );
        assert_eq!(pending["note-a"].deadline, t1 + BACKFILL_NORMAL_DEBOUNCE);
        assert!(!pending["note-a"].urgent);

        // 3. 关弹窗 urgent=true：收紧至 min(existing, t2 + 500ms)
        let t2 = t0 + Duration::from_secs(3);
        schedule_backfill_entry(
            &mut pending,
            "note-a".into(),
            "/tmp/note-a.md".into(),
            true,
            t2,
        );
        assert_eq!(pending["note-a"].deadline, t2 + BACKFILL_URGENT_DEBOUNCE);
        assert!(pending["note-a"].urgent);

        // 4. 若已有 deadline 比新 urgent+500ms 更近，保留更近 deadline
        let t3 = t2 + Duration::from_millis(200);
        schedule_backfill_entry(
            &mut pending,
            "note-a".into(),
            "/tmp/note-a.md".into(),
            true,
            t3,
        );
        assert_eq!(pending["note-a"].deadline, t2 + BACKFILL_URGENT_DEBOUNCE);

        // 5. 若 urgent 等待期间用户再次普通打字，推后至 t4 + 4s 并取消 urgent，防打字期抢跑 ONNX
        let t4 = t2 + Duration::from_millis(300);
        schedule_backfill_entry(
            &mut pending,
            "note-a".into(),
            "/tmp/note-a.md".into(),
            false,
            t4,
        );
        assert_eq!(pending["note-a"].deadline, t4 + BACKFILL_NORMAL_DEBOUNCE);
        assert!(!pending["note-a"].urgent);
    }

    #[test]
    fn backfill_scheduler_defers_non_urgent_while_recording() {
        let mut pending = HashMap::new();
        let t0 = Instant::now();

        schedule_backfill_entry(
            &mut pending,
            "normal".into(),
            "/tmp/normal.md".into(),
            false,
            t0,
        );
        schedule_backfill_entry(
            &mut pending,
            "urgent".into(),
            "/tmp/urgent.md".into(),
            true,
            t0,
        );

        // 录音活跃期到 5s 时两者均已到期：非紧急延后 2s，紧急条目立刻就绪
        let t_check = t0 + Duration::from_secs(5);
        let ready = take_ready_backfill_batch(&mut pending, t_check, true, BACKFILL_MAX_BATCH);
        assert_eq!(ready, vec![("urgent".to_string(), "/tmp/urgent.md".to_string())]);
        assert!(pending.contains_key("normal"));
        assert_eq!(
            pending["normal"].deadline,
            t_check + BACKFILL_RECORDING_DEFER
        );

        // 录音结束且经过 2s 后，非紧急条目正常弹出
        let t_after = t_check + BACKFILL_RECORDING_DEFER;
        let ready_after = take_ready_backfill_batch(&mut pending, t_after, false, BACKFILL_MAX_BATCH);
        assert_eq!(
            ready_after,
            vec![("normal".to_string(), "/tmp/normal.md".to_string())]
        );
        assert!(pending.is_empty());
    }
}
