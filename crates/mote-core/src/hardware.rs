use std::path::{Path, PathBuf};
use std::thread;

#[cfg(not(target_os = "macos"))]
use std::fs;

use serde::{Deserialize, Serialize};

use crate::config::{AsrPreset, EmbeddingPreset, RerankerPreset};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SystemHardwareSummary {
    pub arch: String,
    pub cpu_brand: String,
    pub physical_cores: u32,
    pub total_memory_gb: f64,
    pub available_memory_gb: f64,
    pub disk_free_gb: f64,
}

/// 统一的本地模型硬件适配评估结果（覆盖 Embedding / Reranker / ASR 全部品类）
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelHardwareCheck {
    /// "recommended"（流畅运行）| "caution"（可运行 · 内存偏紧）| "blocked"（不可运行）
    pub level: String,
    /// "ok" | "memory" | "disk" | "arch"
    pub block_reason: String,
    pub can_download: bool,
    pub requires_confirmation: bool,
    pub estimated_peak_mb: u32,
    /// 标出当前机型在该品类下最推荐的默认档位
    pub is_default_pick: bool,
    pub headline: String,
    pub reasons: Vec<String>,
}

/// 兼容旧版 ASR 硬件评估类型名
pub type AsrHardwareCheck = ModelHardwareCheck;

/// 采集当前设备的 CPU 架构、核心数、物理内存与模型目录可用磁盘空间（macOS 走原生 sysctl / statvfs / vm_stat）
pub fn detect_system_hardware(disk_check_path: &Path) -> SystemHardwareSummary {
    let arch = match std::env::consts::ARCH {
        "aarch64" => "arm64".to_string(),
        other => other.to_string(),
    };

    let (cpu_brand, physical_cores, total_memory_gb, available_memory_gb) =
        detect_cpu_and_memory();
    let disk_free_gb = detect_disk_free_gb(disk_check_path);

    SystemHardwareSummary {
        arch,
        cpu_brand,
        physical_cores,
        total_memory_gb: round_2(total_memory_gb),
        available_memory_gb: round_2(available_memory_gb),
        disk_free_gb: round_2(disk_free_gb),
    }
}

fn round_2(v: f64) -> f64 {
    if !v.is_finite() || v < 0.0 {
        0.0
    } else {
        (v * 100.0).round() / 100.0
    }
}

#[cfg(target_os = "macos")]
fn sysctl_string(name: &str) -> Option<String> {
    use std::ffi::CString;
    let c_name = CString::new(name).ok()?;
    let mut size: libc::size_t = 0;
    let ret = unsafe {
        libc::sysctlbyname(
            c_name.as_ptr(),
            std::ptr::null_mut(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if ret != 0 || size == 0 {
        return None;
    }
    let mut buf = vec![0u8; size];
    let ret2 = unsafe {
        libc::sysctlbyname(
            c_name.as_ptr(),
            buf.as_mut_ptr() as *mut libc::c_void,
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if ret2 != 0 {
        return None;
    }
    while buf.last() == Some(&0) {
        buf.pop();
    }
    String::from_utf8(buf).ok().map(|s| s.trim().to_string())
}

#[cfg(target_os = "macos")]
fn sysctl_u64(name: &str) -> Option<u64> {
    use std::ffi::CString;
    let c_name = CString::new(name).ok()?;
    let mut val: u64 = 0;
    let mut size: libc::size_t = std::mem::size_of::<u64>();
    let ret = unsafe {
        libc::sysctlbyname(
            c_name.as_ptr(),
            &mut val as *mut u64 as *mut libc::c_void,
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if ret == 0 {
        Some(val)
    } else {
        None
    }
}

#[cfg(target_os = "macos")]
fn sysctl_u32(name: &str) -> Option<u32> {
    use std::ffi::CString;
    let c_name = CString::new(name).ok()?;
    let mut val: u32 = 0;
    let mut size: libc::size_t = std::mem::size_of::<u32>();
    let ret = unsafe {
        libc::sysctlbyname(
            c_name.as_ptr(),
            &mut val as *mut u32 as *mut libc::c_void,
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if ret == 0 {
        Some(val)
    } else {
        None
    }
}

#[cfg(target_os = "macos")]
fn detect_macos_available_memory_gb(total_gb: f64) -> f64 {
    let output = std::process::Command::new("/usr/bin/vm_stat").output();
    let Ok(out) = output else {
        return (total_gb * 0.5).max(0.0);
    };
    if !out.status.success() {
        return (total_gb * 0.5).max(0.0);
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let mut page_size: u64 = sysctl_u64("hw.pagesize").unwrap_or(16384);
    let mut reclaimable_pages: u64 = 0;

    for line in text.lines() {
        if let Some(pos) = line.find("page size of ") {
            let rest = &line[pos + "page size of ".len()..];
            if let Some(num_str) = rest.split_whitespace().next() {
                if let Ok(ps) = num_str.parse::<u64>() {
                    if ps > 0 {
                        page_size = ps;
                    }
                }
            }
            continue;
        }
        let trimmed = line.trim();
        let is_avail_bucket = trimmed.starts_with("Pages free:")
            || trimmed.starts_with("Pages inactive:")
            || trimmed.starts_with("Pages speculative:")
            || trimmed.starts_with("Pages purgeable:");
        if is_avail_bucket {
            if let Some((_, rhs)) = trimmed.split_once(':') {
                let digits = rhs.trim().trim_end_matches('.');
                if let Ok(pages) = digits.parse::<u64>() {
                    reclaimable_pages = reclaimable_pages.saturating_add(pages);
                }
            }
        }
    }

    if reclaimable_pages == 0 {
        return (total_gb * 0.5).max(0.0);
    }
    let avail_bytes = (reclaimable_pages as f64) * (page_size as f64);
    (avail_bytes / (1024.0 * 1024.0 * 1024.0)).min(total_gb)
}

#[cfg(target_os = "macos")]
fn detect_cpu_and_memory() -> (String, u32, f64, f64) {
    let cpu_brand = sysctl_string("machdep.cpu.brand_string")
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| {
            if std::env::consts::ARCH == "aarch64" {
                "Apple Silicon".to_string()
            } else {
                "macOS CPU".to_string()
            }
        });
    let physical_cores = sysctl_u32("hw.physicalcpu")
        .filter(|&c| c > 0)
        .unwrap_or_else(|| {
            thread::available_parallelism()
                .map(|n| n.get() as u32)
                .unwrap_or(4)
        });
    let total_bytes = sysctl_u64("hw.memsize").unwrap_or(0);
    let total_gb = (total_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
    let avail_gb = detect_macos_available_memory_gb(total_gb);
    (cpu_brand, physical_cores, total_gb, avail_gb)
}

#[cfg(not(target_os = "macos"))]
fn detect_cpu_and_memory() -> (String, u32, f64, f64) {
    let cores = thread::available_parallelism()
        .map(|n| n.get() as u32)
        .unwrap_or(4);
    let mut total_gb = 16.0;
    let mut avail_gb = 8.0;
    if let Ok(meminfo) = fs::read_to_string("/proc/meminfo") {
        for line in meminfo.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                if let Some(kb) = rest
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse::<f64>().ok())
                {
                    total_gb = kb / (1024.0 * 1024.0);
                }
            } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
                if let Some(kb) = rest
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse::<f64>().ok())
                {
                    avail_gb = kb / (1024.0 * 1024.0);
                }
            }
        }
    }
    (std::env::consts::ARCH.to_string(), cores, total_gb, avail_gb)
}

#[cfg(unix)]
fn detect_disk_free_gb(path: &Path) -> f64 {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;

    let mut target = path.to_path_buf();
    while !target.exists() {
        if let Some(parent) = target.parent() {
            if parent == target {
                break;
            }
            target = parent.to_path_buf();
        } else {
            break;
        }
    }
    if !target.exists() {
        target = PathBuf::from("/");
    }

    let Ok(c_path) = CString::new(target.as_os_str().as_bytes()) else {
        return 0.0;
    };
    let mut stat: libc::statvfs = unsafe { std::mem::zeroed() };
    let ret = unsafe { libc::statvfs(c_path.as_ptr(), &mut stat) };
    if ret != 0 {
        return 0.0;
    }
    let block_size = if stat.f_frsize > 0 {
        stat.f_frsize as u128
    } else {
        stat.f_bsize as u128
    };
    let avail_bytes = (stat.f_bavail as u128).saturating_mul(block_size);
    (avail_bytes as f64) / (1024.0 * 1024.0 * 1024.0)
}

#[cfg(not(unix))]
fn detect_disk_free_gb(_path: &Path) -> f64 {
    100.0
}

#[cfg(target_os = "macos")]
/// 探测本机性能核心（P-core）数量：
/// - Apple Silicon 优先读取 `hw.perflevel0.physicalcpu`（避免把推理线程溢出到 E-core 产生屏障拖尾，同时在 Pro/Max/Ultra 上充分释放 6~12 颗 P-core）
/// - Intel Mac 或读取失败时回退到 `hw.physicalcpu`
pub fn detect_performance_cores() -> u32 {
    sysctl_u32("hw.perflevel0.physicalcpu")
        .filter(|&c| c > 0)
        .or_else(|| sysctl_u32("hw.physicalcpu").filter(|&c| c > 0))
        .unwrap_or_else(|| {
            thread::available_parallelism()
                .map(|n| n.get() as u32)
                .unwrap_or(4)
        })
}

#[cfg(not(target_os = "macos"))]
pub fn detect_performance_cores() -> u32 {
    thread::available_parallelism()
        .map(|n| n.get() as u32)
        .unwrap_or(4)
}

/// 推荐的本地 ONNX 常态推理线程数：
/// 匹配性能大核（P-core）数并限制在 `1..=8`，在 M1/M2/M3(4P) 上不溢出到小核，
/// 在 Pro/Max/Ultra(6~12P) 上充分释放大核算力，同时避免超大线程数同步开销。
pub fn recommended_onnx_threads() -> usize {
    (detect_performance_cores() as usize).clamp(1, 8)
}

/// 录音活跃期后台/并发模型（如 Reranker）的静音限流线程数：
/// 取性能核数的一半并限制在 `1..=4`，确保不与实时录音与 ASR 争抢大核。
pub fn recommended_recording_throttled_threads() -> usize {
    ((detect_performance_cores() as usize) / 2).clamp(1, 4)
}

/// 按本机硬件配置返回首次初始化推荐的默认 Embedding 档位：
/// - 物理内存 `< 11.5 GB`（如 8GB 机型）：默认选用极致轻量 `BgeSmallZhV15Int8`；
/// - 物理内存 `>= 11.5 GB`（12GB / 16GB / 24GB+）：默认选用均衡档 `EmbeddingGemma300mQ4`。
pub fn recommended_default_embedding_preset(hw: &SystemHardwareSummary) -> EmbeddingPreset {
    if hw.total_memory_gb < 11.5 {
        EmbeddingPreset::BgeSmallZhV15Int8
    } else {
        EmbeddingPreset::EmbeddingGemma300mQ4
    }
}

/// 按目标 Embedding 档位评估本机硬件适配级别
pub fn evaluate_embedding_hardware(
    preset: &EmbeddingPreset,
    hw: &SystemHardwareSummary,
) -> ModelHardwareCheck {
    match preset {
        EmbeddingPreset::LexicalOnly => ModelHardwareCheck {
            level: "recommended".to_string(),
            block_reason: "ok".to_string(),
            can_download: false,
            requires_confirmation: false,
            estimated_peak_mb: 0,
            is_default_pick: false,
            headline: "零权重本地词项引擎，全机型流畅运行".to_string(),
            reasons: vec!["无需下载外部模型权重，预计峰值内存 0 MB".to_string()],
        },
        EmbeddingPreset::BgeSmallZhV15Int8 => {
            let is_default_pick = hw.total_memory_gb < 11.5;
            if hw.disk_free_gb < 0.2 {
                ModelHardwareCheck {
                    level: "blocked".to_string(),
                    block_reason: "disk".to_string(),
                    can_download: false,
                    requires_confirmation: false,
                    estimated_peak_mb: 150,
                    is_default_pick,
                    headline: "磁盘空间不足，无法下载轻量语义模型".to_string(),
                    reasons: vec![format!(
                        "模型目录可用磁盘 {:.2} GB，至少需要 0.20 GB（预计峰值内存约 150 MB）",
                        hw.disk_free_gb
                    )],
                }
            } else {
                ModelHardwareCheck {
                    level: "recommended".to_string(),
                    block_reason: "ok".to_string(),
                    can_download: true,
                    requires_confirmation: false,
                    estimated_peak_mb: 150,
                    is_default_pick,
                    headline: if is_default_pick {
                        "本机推荐：极致轻量，小内存机型流畅运行".to_string()
                    } else {
                        "流畅运行：极致轻量语义模型，几乎零内存负担".to_string()
                    },
                    reasons: vec![format!(
                        "本机内存 {:.0} GB，预计推理峰值仅约 150 MB，模型目录剩余 {:.1} GB",
                        hw.total_memory_gb, hw.disk_free_gb
                    )],
                }
            }
        }
        EmbeddingPreset::EmbeddingGemma300mQ4 => {
            if hw.total_memory_gb < 7.5 || (hw.total_memory_gb < 11.5 && hw.arch != "arm64") {
                return ModelHardwareCheck {
                    level: "blocked".to_string(),
                    block_reason: "memory".to_string(),
                    can_download: false,
                    requires_confirmation: false,
                    estimated_peak_mb: 1000,
                    is_default_pick: false,
                    headline: "本机内存不足，无法稳定运行 EmbeddingGemma-300M".to_string(),
                    reasons: vec![format!(
                        "本机物理内存 {:.1} GB（{}），该模型推理峰值约 1.0 GB，建议改用极致轻量 bge-small-zh-v1.5",
                        hw.total_memory_gb, hw.arch
                    )],
                };
            }
            let is_default_pick = hw.total_memory_gb >= 11.5;
            if hw.disk_free_gb < 0.7 {
                return ModelHardwareCheck {
                    level: "blocked".to_string(),
                    block_reason: "disk".to_string(),
                    can_download: false,
                    requires_confirmation: false,
                    estimated_peak_mb: 1000,
                    is_default_pick,
                    headline: "磁盘空间不足，无法下载 EmbeddingGemma-300M".to_string(),
                    reasons: vec![format!(
                        "模型目录可用磁盘 {:.2} GB，至少需要 0.70 GB（预计峰值内存约 1.0 GB）",
                        hw.disk_free_gb
                    )],
                };
            }
            if hw.total_memory_gb < 11.5 && hw.arch == "arm64" {
                ModelHardwareCheck {
                    level: "caution".to_string(),
                    block_reason: "ok".to_string(),
                    can_download: true,
                    requires_confirmation: true,
                    estimated_peak_mb: 1000,
                    is_default_pick: false,
                    headline: "可运行 · 内存偏紧：8GB Apple Silicon 推理时占用较高".to_string(),
                    reasons: vec![
                        format!(
                            "本机内存 {:.0} GB（arm64），推理峰值约 1.0 GB，连续处理长文时可能挤压系统内存",
                            hw.total_memory_gb
                        ),
                        "更稳妥的选择是本机推荐的 bge-small-zh-v1.5（峰值仅约 150 MB）".to_string(),
                    ],
                }
            } else {
                ModelHardwareCheck {
                    level: "recommended".to_string(),
                    block_reason: "ok".to_string(),
                    can_download: true,
                    requires_confirmation: false,
                    estimated_peak_mb: 1000,
                    is_default_pick: true,
                    headline: "本机推荐：精度与速度均衡，空闲 60 秒自动卸载".to_string(),
                    reasons: vec![format!(
                        "本机内存 {:.0} GB，预计推理峰值约 1.0 GB，模型目录剩余 {:.1} GB",
                        hw.total_memory_gb, hw.disk_free_gb
                    )],
                }
            }
        }
        EmbeddingPreset::Qwen3Embedding06bQ4 => {
            if hw.total_memory_gb < 15.5 {
                return ModelHardwareCheck {
                    level: "blocked".to_string(),
                    block_reason: "memory".to_string(),
                    can_download: false,
                    requires_confirmation: false,
                    estimated_peak_mb: 1800,
                    is_default_pick: false,
                    headline: "本机内存不足，无法运行 Qwen3-Embedding-0.6B".to_string(),
                    reasons: vec![format!(
                        "本机物理内存 {:.1} GB（最低要求 16 GB，推荐 ≥ 24 GB），0.6B 模型推理峰值约 1.8 GB",
                        hw.total_memory_gb
                    )],
                };
            }
            if hw.disk_free_gb < 1.2 {
                return ModelHardwareCheck {
                    level: "blocked".to_string(),
                    block_reason: "disk".to_string(),
                    can_download: false,
                    requires_confirmation: false,
                    estimated_peak_mb: 1800,
                    is_default_pick: false,
                    headline: "磁盘空间不足，无法下载 Qwen3-Embedding-0.6B".to_string(),
                    reasons: vec![format!(
                        "模型目录可用磁盘 {:.2} GB，至少需要 1.20 GB（预计峰值内存约 1.8 GB）",
                        hw.disk_free_gb
                    )],
                };
            }
            if hw.total_memory_gb < 23.5 {
                ModelHardwareCheck {
                    level: "caution".to_string(),
                    block_reason: "ok".to_string(),
                    can_download: true,
                    requires_confirmation: true,
                    estimated_peak_mb: 1800,
                    is_default_pick: false,
                    headline: "可运行 · 内存偏紧：16GB 机型运行 0.6B 模型内存压力较高".to_string(),
                    reasons: vec![format!(
                        "本机内存 {:.0} GB（流畅推荐 ≥ 24 GB），推理峰值约 1.8 GB，批量索引时建议避免同时重度办公",
                        hw.total_memory_gb
                    )],
                }
            } else {
                ModelHardwareCheck {
                    level: "recommended".to_string(),
                    block_reason: "ok".to_string(),
                    can_download: true,
                    requires_confirmation: false,
                    estimated_peak_mb: 1800,
                    is_default_pick: false,
                    headline: "流畅运行：大内存机型可稳定发挥 0.6B 高精度召回".to_string(),
                    reasons: vec![format!(
                        "本机内存 {:.0} GB，预计推理峰值约 1.8 GB，模型目录剩余 {:.1} GB",
                        hw.total_memory_gb, hw.disk_free_gb
                    )],
                }
            }
        }
    }
}

/// 按目标 Reranker 档位评估本机硬件适配级别
pub fn evaluate_reranker_hardware(
    preset: RerankerPreset,
    hw: &SystemHardwareSummary,
) -> ModelHardwareCheck {
    match preset {
        RerankerPreset::Disabled => ModelHardwareCheck {
            level: "recommended".to_string(),
            block_reason: "ok".to_string(),
            can_download: false,
            requires_confirmation: false,
            estimated_peak_mb: 0,
            is_default_pick: true,
            headline: "本机推荐：零额外内存开销的本地轻量精排".to_string(),
            reasons: vec!["无需下载模型，预计峰值内存 0 MB".to_string()],
        },
        RerankerPreset::RemoteApi => ModelHardwareCheck {
            level: "recommended".to_string(),
            block_reason: "ok".to_string(),
            can_download: false,
            requires_confirmation: false,
            estimated_peak_mb: 0,
            is_default_pick: false,
            headline: "直连远端或本地 HTTP Rerank API，不占用本机内存".to_string(),
            reasons: vec!["零本地模型权重占用，预计峰值内存 0 MB".to_string()],
        },
        RerankerPreset::JinaRerankerV2BaseInt8 => {
            if hw.total_memory_gb < 7.5 {
                return ModelHardwareCheck {
                    level: "blocked".to_string(),
                    block_reason: "memory".to_string(),
                    can_download: false,
                    requires_confirmation: false,
                    estimated_peak_mb: 750,
                    is_default_pick: false,
                    headline: "本机内存不足，无法运行 Jina Reranker v2 Base".to_string(),
                    reasons: vec![format!(
                        "本机物理内存 {:.1} GB（最低要求 8 GB，推荐 ≥ 16 GB），重排推理峰值约 750 MB",
                        hw.total_memory_gb
                    )],
                };
            }
            if hw.disk_free_gb < 0.8 {
                return ModelHardwareCheck {
                    level: "blocked".to_string(),
                    block_reason: "disk".to_string(),
                    can_download: false,
                    requires_confirmation: false,
                    estimated_peak_mb: 750,
                    is_default_pick: false,
                    headline: "磁盘空间不足，无法下载 Jina Reranker v2 Base".to_string(),
                    reasons: vec![format!(
                        "模型目录可用磁盘 {:.2} GB，至少需要 0.80 GB（预计峰值内存约 750 MB）",
                        hw.disk_free_gb
                    )],
                };
            }
            if hw.total_memory_gb < 15.5 {
                ModelHardwareCheck {
                    level: "caution".to_string(),
                    block_reason: "ok".to_string(),
                    can_download: true,
                    requires_confirmation: true,
                    estimated_peak_mb: 750,
                    is_default_pick: false,
                    headline: "可运行 · 内存偏紧：问笔记重排时将占用约 750 MB 内存".to_string(),
                    reasons: vec![format!(
                        "本机内存 {:.0} GB（流畅推荐 ≥ 16 GB），仅在问笔记时按需加载且空闲 60 秒自动卸载",
                        hw.total_memory_gb
                    )],
                }
            } else {
                ModelHardwareCheck {
                    level: "recommended".to_string(),
                    block_reason: "ok".to_string(),
                    can_download: true,
                    requires_confirmation: false,
                    estimated_peak_mb: 750,
                    is_default_pick: false,
                    headline: "流畅运行：均衡级多语言深度重排，按需加载".to_string(),
                    reasons: vec![format!(
                        "本机内存 {:.0} GB，预计推理峰值约 750 MB，模型目录剩余 {:.1} GB",
                        hw.total_memory_gb, hw.disk_free_gb
                    )],
                }
            }
        }
        RerankerPreset::BgeRerankerV2M3Int8 => {
            if hw.total_memory_gb < 15.5 {
                return ModelHardwareCheck {
                    level: "blocked".to_string(),
                    block_reason: "memory".to_string(),
                    can_download: false,
                    requires_confirmation: false,
                    estimated_peak_mb: 1500,
                    is_default_pick: false,
                    headline: "本机内存不足，无法运行 BGE Reranker v2 M3".to_string(),
                    reasons: vec![format!(
                        "本机物理内存 {:.1} GB（最低要求 16 GB，流畅推荐 ≥ 24 GB），该模型推理峰值约 1.5 GB",
                        hw.total_memory_gb
                    )],
                };
            }
            if hw.disk_free_gb < 1.6 {
                return ModelHardwareCheck {
                    level: "blocked".to_string(),
                    block_reason: "disk".to_string(),
                    can_download: false,
                    requires_confirmation: false,
                    estimated_peak_mb: 1500,
                    is_default_pick: false,
                    headline: "磁盘空间不足，无法下载 BGE Reranker v2 M3".to_string(),
                    reasons: vec![format!(
                        "模型目录可用磁盘 {:.2} GB，至少需要 1.60 GB（预计峰值内存约 1.5 GB）",
                        hw.disk_free_gb
                    )],
                };
            }
            if hw.total_memory_gb < 23.5 {
                ModelHardwareCheck {
                    level: "caution".to_string(),
                    block_reason: "ok".to_string(),
                    can_download: true,
                    requires_confirmation: true,
                    estimated_peak_mb: 1500,
                    is_default_pick: false,
                    headline: "可运行 · 内存偏紧：16GB 机型运行 M3 深度重排内存占用较高".to_string(),
                    reasons: vec![format!(
                        "本机内存 {:.0} GB（流畅推荐 ≥ 24 GB），推理峰值约 1.5 GB，可按需开启并在空闲 60 秒自动卸载",
                        hw.total_memory_gb
                    )],
                }
            } else {
                ModelHardwareCheck {
                    level: "recommended".to_string(),
                    block_reason: "ok".to_string(),
                    can_download: true,
                    requires_confirmation: false,
                    estimated_peak_mb: 1500,
                    is_default_pick: false,
                    headline: "流畅运行：大内存机型可畅享顶级中文长文重排精度".to_string(),
                    reasons: vec![format!(
                        "本机内存 {:.0} GB，预计推理峰值约 1.5 GB，模型目录剩余 {:.1} GB",
                        hw.total_memory_gb, hw.disk_free_gb
                    )],
                }
            }
        }
        RerankerPreset::Qwen3Reranker06bInt8 => {
            if hw.total_memory_gb < 15.5 {
                return ModelHardwareCheck {
                    level: "blocked".to_string(),
                    block_reason: "memory".to_string(),
                    can_download: false,
                    requires_confirmation: false,
                    estimated_peak_mb: 1400,
                    is_default_pick: false,
                    headline: "本机内存不足，无法运行 Qwen3-Reranker-0.6B".to_string(),
                    reasons: vec![format!(
                        "本机物理内存 {:.1} GB（最低要求 16 GB，流畅推荐 ≥ 24 GB），该模型推理峰值约 1.4 GB",
                        hw.total_memory_gb
                    )],
                };
            }
            if hw.disk_free_gb < 1.6 {
                return ModelHardwareCheck {
                    level: "blocked".to_string(),
                    block_reason: "disk".to_string(),
                    can_download: false,
                    requires_confirmation: false,
                    estimated_peak_mb: 1400,
                    is_default_pick: false,
                    headline: "磁盘空间不足，无法下载 Qwen3-Reranker-0.6B".to_string(),
                    reasons: vec![format!(
                        "模型目录可用磁盘 {:.2} GB，至少需要 1.60 GB（预计峰值内存约 1.4 GB）",
                        hw.disk_free_gb
                    )],
                };
            }
            if hw.total_memory_gb < 23.5 {
                ModelHardwareCheck {
                    level: "caution".to_string(),
                    block_reason: "ok".to_string(),
                    can_download: true,
                    requires_confirmation: true,
                    estimated_peak_mb: 1400,
                    is_default_pick: false,
                    headline: "可运行 · 内存偏紧：16GB 机型运行 Qwen3-0.6B 重排内存占用较高".to_string(),
                    reasons: vec![format!(
                        "本机内存 {:.0} GB（流畅推荐 ≥ 24 GB），推理峰值约 1.4 GB，空闲 60 秒自动卸载释放内存",
                        hw.total_memory_gb
                    )],
                }
            } else {
                ModelHardwareCheck {
                    level: "recommended".to_string(),
                    block_reason: "ok".to_string(),
                    can_download: true,
                    requires_confirmation: false,
                    estimated_peak_mb: 1400,
                    is_default_pick: false,
                    headline: "流畅运行：新一代中文与代码推理重排，Apache 2.0 商用无忧".to_string(),
                    reasons: vec![format!(
                        "本机内存 {:.0} GB，预计推理峰值约 1.4 GB，模型目录剩余 {:.1} GB",
                        hw.total_memory_gb, hw.disk_free_gb
                    )],
                }
            }
        }
    }
}

/// 按目标 ASR 档位评估本机硬件适配级别
pub fn evaluate_asr_hardware(
    preset: AsrPreset,
    hw: &SystemHardwareSummary,
) -> ModelHardwareCheck {
    match preset {
        AsrPreset::FunAsrNano2512Int8 => {
            if hw.total_memory_gb < 11.5 {
                return ModelHardwareCheck {
                    level: "blocked".to_string(),
                    block_reason: "memory".to_string(),
                    can_download: false,
                    requires_confirmation: false,
                    estimated_peak_mb: 2200,
                    is_default_pick: false,
                    headline: "本机内存不足，无法运行本地高精度语音模型".to_string(),
                    reasons: vec![format!(
                        "系统物理内存为 {:.1} GB（最低要求 12 GB，推荐 ≥ 16 GB arm64 或 ≥ 24 GB），该模型推理峰值约 2.2 GB",
                        hw.total_memory_gb
                    )],
                };
            }
            if hw.disk_free_gb < 2.5 {
                return ModelHardwareCheck {
                    level: "blocked".to_string(),
                    block_reason: "disk".to_string(),
                    can_download: false,
                    requires_confirmation: false,
                    estimated_peak_mb: 2200,
                    is_default_pick: false,
                    headline: "磁盘空间不足，无法下载本地高精度语音模型".to_string(),
                    reasons: vec![format!(
                        "模型目录可用磁盘仅 {:.2} GB，下载与解压至少需要 2.50 GB（预计峰值内存约 2.2 GB）",
                        hw.disk_free_gb
                    )],
                };
            }

            if hw.total_memory_gb >= 23.5 || (hw.arch == "arm64" && hw.total_memory_gb >= 15.5) {
                let mut reasons = vec![
                    format!(
                        "{}（{} 核 {}）支持稳定本地高精度推理",
                        hw.cpu_brand, hw.physical_cores, hw.arch
                    ),
                    format!(
                        "总内存 {:.0} GB（当前可用约 {:.1} GB），预计峰值约 2.2 GB，模型目录剩余 {:.1} GB",
                        hw.total_memory_gb, hw.available_memory_gb, hw.disk_free_gb
                    ),
                ];
                if hw.available_memory_gb > 0.0 && hw.available_memory_gb < 2.5 {
                    reasons.push(
                        "当前系统剩余可用内存偏紧，推理时建议关闭部分占内存应用以获更稳速度"
                            .to_string(),
                    );
                }
                return ModelHardwareCheck {
                    level: "recommended".to_string(),
                    block_reason: "ok".to_string(),
                    can_download: true,
                    requires_confirmation: false,
                    estimated_peak_mb: 2200,
                    is_default_pick: false,
                    headline: "流畅运行：芯片与内存均满足本地高精度语音模型要求".to_string(),
                    reasons,
                };
            }

            let mut caution_reasons = Vec::new();
            if hw.arch != "arm64" {
                caution_reasons.push(format!(
                    "当前为 {} 架构（非 Apple Silicon），大模型推理耗时与风扇负载会高于 M 系列芯片",
                    hw.arch
                ));
            }
            if hw.total_memory_gb < 15.5 {
                caution_reasons.push(format!(
                    "系统总内存为 {:.1} GB（流畅推荐 ≥ 16 GB arm64 或 ≥ 24 GB），运行约 2.2 GB 峰值语音大模型时内存压力较高",
                    hw.total_memory_gb
                ));
            }
            if caution_reasons.is_empty() {
                caution_reasons.push("可继续下载安装，建议下载完成后执行一次冷启动自检".to_string());
            }
            ModelHardwareCheck {
                level: "caution".to_string(),
                block_reason: "ok".to_string(),
                can_download: true,
                requires_confirmation: true,
                estimated_peak_mb: 2200,
                is_default_pick: false,
                headline: "可运行 · 内存偏紧：可以安装，但推理耗时或内存占用较高".to_string(),
                reasons: caution_reasons,
            }
        }
        AsrPreset::SenseVoiceSmallInt8 => {
            if hw.disk_free_gb < 0.6 {
                ModelHardwareCheck {
                    level: "blocked".to_string(),
                    block_reason: "disk".to_string(),
                    can_download: false,
                    requires_confirmation: false,
                    estimated_peak_mb: 550,
                    is_default_pick: true,
                    headline: "磁盘空间不足，无法下载本地轻量语音模型".to_string(),
                    reasons: vec![format!(
                        "模型目录剩余磁盘 {:.2} GB，至少需要 0.60 GB（预计峰值内存约 550 MB）",
                        hw.disk_free_gb
                    )],
                }
            } else {
                ModelHardwareCheck {
                    level: "recommended".to_string(),
                    block_reason: "ok".to_string(),
                    can_download: true,
                    requires_confirmation: false,
                    estimated_peak_mb: 550,
                    is_default_pick: true,
                    headline: "本机推荐：极速轻量离线语音模型，适配几乎全部设备".to_string(),
                    reasons: vec![format!(
                        "总内存 {:.0} GB，预计推理峰值约 550 MB，模型目录剩余 {:.1} GB（需约 230 MB）",
                        hw.total_memory_gb, hw.disk_free_gb
                    )],
                }
            }
        }
        AsrPreset::RemoteApi => ModelHardwareCheck {
            level: "recommended".to_string(),
            block_reason: "ok".to_string(),
            can_download: false,
            requires_confirmation: false,
            estimated_peak_mb: 0,
            is_default_pick: false,
            headline: "无需下载本地大模型，直接使用第三方云端转写 API".to_string(),
            reasons: vec!["零本地权重占用，适合轻薄设备或追求云端顶级精度的场景".to_string()],
        },
        AsrPreset::Disabled => ModelHardwareCheck {
            level: "recommended".to_string(),
            block_reason: "ok".to_string(),
            can_download: false,
            requires_confirmation: false,
            estimated_peak_mb: 0,
            is_default_pick: false,
            headline: "语音转写已关闭".to_string(),
            reasons: Vec::new(),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_hw(arch: &str, total_gb: f64, disk_gb: f64) -> SystemHardwareSummary {
        SystemHardwareSummary {
            arch: arch.to_string(),
            cpu_brand: if arch == "arm64" {
                "Apple M3".to_string()
            } else {
                "Intel Core i7".to_string()
            },
            physical_cores: 8,
            total_memory_gb: total_gb,
            available_memory_gb: (total_gb * 0.5).max(1.0),
            disk_free_gb: disk_gb,
        }
    }

    #[test]
    fn embedding_hardware_matrix_boundaries() {
        let arm_8g = mk_hw("arm64", 8.0, 50.0);
        let intel_8g = mk_hw("x86_64", 8.0, 50.0);
        let arm_12g = mk_hw("arm64", 12.0, 50.0);
        let arm_16g = mk_hw("arm64", 16.0, 50.0);
        let intel_16g = mk_hw("x86_64", 16.0, 50.0);
        let arm_24g = mk_hw("arm64", 24.0, 50.0);
        let low_disk = mk_hw("arm64", 24.0, 0.1);

        // LexicalOnly 永远 recommended，不可下载，峰值 0
        let lex = evaluate_embedding_hardware(&EmbeddingPreset::LexicalOnly, &arm_8g);
        assert_eq!(lex.level, "recommended");
        assert_eq!(lex.block_reason, "ok");
        assert!(!lex.can_download);
        assert_eq!(lex.estimated_peak_mb, 0);

        // 8GB arm64: BGE default_pick + recommended; Gemma caution; Qwen3 blocked(memory)
        let bge_8 = evaluate_embedding_hardware(&EmbeddingPreset::BgeSmallZhV15Int8, &arm_8g);
        assert_eq!(bge_8.level, "recommended");
        assert!(bge_8.is_default_pick);
        assert_eq!(bge_8.estimated_peak_mb, 150);

        let gemma_8_arm = evaluate_embedding_hardware(&EmbeddingPreset::EmbeddingGemma300mQ4, &arm_8g);
        assert_eq!(gemma_8_arm.level, "caution");
        assert!(gemma_8_arm.can_download);
        assert!(gemma_8_arm.requires_confirmation);
        assert!(!gemma_8_arm.is_default_pick);
        assert_eq!(gemma_8_arm.estimated_peak_mb, 1000);

        // 8GB Intel: Gemma blocked(memory)
        let gemma_8_x86 = evaluate_embedding_hardware(&EmbeddingPreset::EmbeddingGemma300mQ4, &intel_8g);
        assert_eq!(gemma_8_x86.level, "blocked");
        assert_eq!(gemma_8_x86.block_reason, "memory");
        assert!(!gemma_8_x86.can_download);

        let qwen_8 = evaluate_embedding_hardware(&EmbeddingPreset::Qwen3Embedding06bQ4, &arm_8g);
        assert_eq!(qwen_8.level, "blocked");
        assert_eq!(qwen_8.block_reason, "memory");
        assert_eq!(qwen_8.estimated_peak_mb, 1800);

        // 12GB: Gemma default_pick + recommended; BGE recommended(not default); Qwen3 blocked(memory)
        let gemma_12 = evaluate_embedding_hardware(&EmbeddingPreset::EmbeddingGemma300mQ4, &arm_12g);
        assert_eq!(gemma_12.level, "recommended");
        assert!(gemma_12.is_default_pick);
        assert!(!evaluate_embedding_hardware(&EmbeddingPreset::BgeSmallZhV15Int8, &arm_12g).is_default_pick);
        let qwen_12 = evaluate_embedding_hardware(&EmbeddingPreset::Qwen3Embedding06bQ4, &arm_12g);
        assert_eq!(qwen_12.level, "blocked");
        assert_eq!(qwen_12.block_reason, "memory");

        // 16GB arm64 & Intel: Qwen3 caution
        for hw in [&arm_16g, &intel_16g] {
            let qwen_16 = evaluate_embedding_hardware(&EmbeddingPreset::Qwen3Embedding06bQ4, hw);
            assert_eq!(qwen_16.level, "caution");
            assert!(qwen_16.can_download);
            assert!(qwen_16.requires_confirmation);
        }

        // 24GB: Qwen3 recommended
        let qwen_24 = evaluate_embedding_hardware(&EmbeddingPreset::Qwen3Embedding06bQ4, &arm_24g);
        assert_eq!(qwen_24.level, "recommended");
        assert!(!qwen_24.requires_confirmation);

        // 磁盘不足（内存足）：blocked(disk)
        for p in [
            EmbeddingPreset::BgeSmallZhV15Int8,
            EmbeddingPreset::EmbeddingGemma300mQ4,
            EmbeddingPreset::Qwen3Embedding06bQ4,
        ] {
            let chk = evaluate_embedding_hardware(&p, &low_disk);
            assert_eq!(chk.level, "blocked");
            assert_eq!(chk.block_reason, "disk");
            assert!(!chk.can_download);
        }

        // 首启默认推荐
        assert_eq!(recommended_default_embedding_preset(&arm_8g), EmbeddingPreset::BgeSmallZhV15Int8);
        assert_eq!(recommended_default_embedding_preset(&arm_12g), EmbeddingPreset::EmbeddingGemma300mQ4);
        assert_eq!(recommended_default_embedding_preset(&arm_16g), EmbeddingPreset::EmbeddingGemma300mQ4);
    }

    #[test]
    fn reranker_hardware_matrix_boundaries() {
        let low_6g = mk_hw("arm64", 6.0, 50.0);
        let arm_8g = mk_hw("arm64", 8.0, 50.0);
        let arm_12g = mk_hw("arm64", 12.0, 50.0);
        let arm_16g = mk_hw("arm64", 16.0, 50.0);
        let arm_24g = mk_hw("arm64", 24.0, 50.0);
        let low_disk = mk_hw("arm64", 24.0, 0.5);

        let dis = evaluate_reranker_hardware(RerankerPreset::Disabled, &arm_8g);
        assert_eq!(dis.level, "recommended");
        assert!(dis.is_default_pick);
        assert!(!dis.can_download);

        let rem = evaluate_reranker_hardware(RerankerPreset::RemoteApi, &arm_8g);
        assert_eq!(rem.level, "recommended");
        assert!(!rem.is_default_pick);
        assert!(!rem.can_download);

        // Jina: <7.5 blocked(memory), 8~12GB caution, >=15.5 recommended
        assert_eq!(
            evaluate_reranker_hardware(RerankerPreset::JinaRerankerV2BaseInt8, &low_6g).block_reason,
            "memory"
        );
        for hw in [&arm_8g, &arm_12g] {
            let c = evaluate_reranker_hardware(RerankerPreset::JinaRerankerV2BaseInt8, hw);
            assert_eq!(c.level, "caution");
            assert!(c.requires_confirmation);
            assert_eq!(c.estimated_peak_mb, 750);
        }
        assert_eq!(
            evaluate_reranker_hardware(RerankerPreset::JinaRerankerV2BaseInt8, &arm_16g).level,
            "recommended"
        );

        // BGE M3: <15.5 blocked(memory), 16GB caution, >=23.5 recommended
        for hw in [&arm_8g, &arm_12g] {
            let c = evaluate_reranker_hardware(RerankerPreset::BgeRerankerV2M3Int8, hw);
            assert_eq!(c.level, "blocked");
            assert_eq!(c.block_reason, "memory");
            assert_eq!(c.estimated_peak_mb, 1500);
        }
        let m3_16 = evaluate_reranker_hardware(RerankerPreset::BgeRerankerV2M3Int8, &arm_16g);
        assert_eq!(m3_16.level, "caution");
        assert!(m3_16.requires_confirmation);
        assert_eq!(
            evaluate_reranker_hardware(RerankerPreset::BgeRerankerV2M3Int8, &arm_24g).level,
            "recommended"
        );

        // Qwen3-Reranker-0.6B: <15.5 blocked(memory), 16GB caution, >=23.5 recommended
        for hw in [&arm_8g, &arm_12g] {
            let c = evaluate_reranker_hardware(RerankerPreset::Qwen3Reranker06bInt8, hw);
            assert_eq!(c.level, "blocked");
            assert_eq!(c.block_reason, "memory");
            assert_eq!(c.estimated_peak_mb, 1400);
        }
        let q3_16 = evaluate_reranker_hardware(RerankerPreset::Qwen3Reranker06bInt8, &arm_16g);
        assert_eq!(q3_16.level, "caution");
        assert!(q3_16.requires_confirmation);
        assert_eq!(
            evaluate_reranker_hardware(RerankerPreset::Qwen3Reranker06bInt8, &arm_24g).level,
            "recommended"
        );

        // 磁盘不足
        for p in [
            RerankerPreset::JinaRerankerV2BaseInt8,
            RerankerPreset::BgeRerankerV2M3Int8,
            RerankerPreset::Qwen3Reranker06bInt8,
        ] {
            let c = evaluate_reranker_hardware(p, &low_disk);
            assert_eq!(c.level, "blocked");
            assert_eq!(c.block_reason, "disk");
        }
    }

    #[test]
    fn asr_hardware_matrix_boundaries() {
        let arm_8g = mk_hw("arm64", 8.0, 50.0);
        let arm_12g = mk_hw("arm64", 12.0, 50.0);
        let arm_16g = mk_hw("arm64", 16.0, 50.0);
        let intel_16g = mk_hw("x86_64", 16.0, 50.0);
        let intel_24g = mk_hw("x86_64", 24.0, 50.0);
        let low_disk = mk_hw("arm64", 24.0, 2.0);
        let tiny_disk = mk_hw("arm64", 16.0, 0.4);

        // SenseVoice: default_pick=true, <0.6GB blocked(disk), else recommended
        let sv_ok = evaluate_asr_hardware(AsrPreset::SenseVoiceSmallInt8, &arm_8g);
        assert_eq!(sv_ok.level, "recommended");
        assert!(sv_ok.is_default_pick);
        assert_eq!(sv_ok.estimated_peak_mb, 550);

        let sv_disk = evaluate_asr_hardware(AsrPreset::SenseVoiceSmallInt8, &tiny_disk);
        assert_eq!(sv_disk.level, "blocked");
        assert_eq!(sv_disk.block_reason, "disk");

        // FunASR-Nano: 8GB 必须 blocked(memory) 修复旧版误放行！
        let fun_8 = evaluate_asr_hardware(AsrPreset::FunAsrNano2512Int8, &arm_8g);
        assert_eq!(fun_8.level, "blocked");
        assert_eq!(fun_8.block_reason, "memory");
        assert!(!fun_8.can_download);
        assert_eq!(fun_8.estimated_peak_mb, 2200);

        // 12GB arm64 & 16GB Intel: caution
        for hw in [&arm_12g, &intel_16g] {
            let c = evaluate_asr_hardware(AsrPreset::FunAsrNano2512Int8, hw);
            assert_eq!(c.level, "caution");
            assert!(c.can_download);
            assert!(c.requires_confirmation);
        }

        // 16GB arm64 & 24GB Intel: recommended
        for hw in [&arm_16g, &intel_24g] {
            let c = evaluate_asr_hardware(AsrPreset::FunAsrNano2512Int8, hw);
            assert_eq!(c.level, "recommended");
            assert!(c.can_download);
            assert!(!c.requires_confirmation);
        }

        // 磁盘不足 2.5GB: blocked(disk)
        let fun_disk = evaluate_asr_hardware(AsrPreset::FunAsrNano2512Int8, &low_disk);
        assert_eq!(fun_disk.level, "blocked");
        assert_eq!(fun_disk.block_reason, "disk");
        assert!(!fun_disk.can_download);
    }

    #[test]
    fn performance_core_thread_recommendations_are_bounded() {
        let p_cores = detect_performance_cores();
        let normal = recommended_onnx_threads();
        let throttled = recommended_recording_throttled_threads();
        assert!(p_cores >= 1);
        assert!((1..=8).contains(&normal));
        assert!((1..=4).contains(&throttled));
        assert!(throttled <= normal);
    }
}
