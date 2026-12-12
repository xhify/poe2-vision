use crate::state::LogBuffer;
use parking_lot::RwLock;
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom};
#[cfg(windows)]
use std::os::windows::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime};
use windows_capture::window::Window;

/// High-level gameplay area category inferred from PoE 2 `Client.txt`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ZoneKind {
    #[default]
    Unknown,
    Town,
    Hideout,
    CombatArea,
}

impl ZoneKind {
    pub fn short_label(self) -> &'static str {
        match self {
            Self::Unknown => "未知区域",
            Self::Town => "城镇",
            Self::Hideout => "藏身处",
            Self::CombatArea => "战斗地图",
        }
    }

    #[inline]
    pub fn is_safe_zone(self) -> bool {
        matches!(self, Self::Town | Self::Hideout)
    }
}

/// Live game-state snapshot extracted exclusively from PoE 2's official `Client.txt` log file.
#[derive(Debug, Clone)]
pub struct ClientLogSnapshot {
    pub enabled: bool,
    pub connected: bool,
    pub log_path: String,
    pub status_text: String,
    /// Engine internal area ID (e.g. `G1_town`, `MapLostTowers`, `HideoutShoreline`).
    pub area_id: Option<String>,
    /// Human-readable localized zone name from `You have entered ...` / `你已进入 ...`.
    pub zone_name: String,
    /// Monster/area level reported by `Generating level N`.
    pub area_level: Option<u32>,
    pub zone_kind: ZoneKind,
    /// True while transitioning between instances (`Connecting to instance server` / `Generating level`).
    pub is_loading: bool,
    /// Monotonically increments whenever a new loading transition begins (used for race-free visual early-clear).
    pub loading_seq: u64,
    /// Monotonically increments on every area change so trackers/breadcrumbs can auto-reset cleanly.
    pub zone_generation: u64,
    /// Latest parsed event summary for diagnostics.
    pub last_event: String,
    pub event_count: u64,
}

impl Default for ClientLogSnapshot {
    fn default() -> Self {
        Self {
            enabled: true,
            connected: false,
            log_path: String::new(),
            status_text: "未定位 Client.txt".to_string(),
            area_id: None,
            zone_name: String::new(),
            area_level: None,
            zone_kind: ZoneKind::Unknown,
            is_loading: false,
            loading_seq: 0,
            zone_generation: 0,
            last_event: String::new(),
            event_count: 0,
        }
    }
}

impl ClientLogSnapshot {
    /// True when the watcher is active and reliably knows the player is inside a safe hub.
    #[inline]
    pub fn in_safe_zone(&self) -> bool {
        self.enabled && self.connected && self.zone_kind.is_safe_zone()
    }

    /// True when the watcher is active and the game client is currently loading into a new area.
    #[inline]
    pub fn loading_active(&self) -> bool {
        self.enabled && self.connected && self.is_loading
    }

    /// Compact display title for toolbar / telemetry.
    pub fn display_zone(&self) -> String {
        if !self.zone_name.is_empty() {
            self.zone_name.clone()
        } else if let Some(id) = &self.area_id {
            id.clone()
        } else {
            self.zone_kind.short_label().to_string()
        }
    }
}

/// Parsed semantic event from a single line of `Client.txt`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ClientLogEvent {
    ConnectingInstance,
    GeneratingArea { level: u32, area_id: String },
    EnteredZone { zone_name: String },
    PlayerSlain { message: String },
}

/// Classify a PoE 2 internal area ID (e.g. `G1_town`, `Hideout...`, `MapLostTowers`) into `ZoneKind`.
pub fn classify_area_id(area_id: &str) -> ZoneKind {
    let low = area_id.trim().to_ascii_lowercase();
    if low.is_empty() {
        return ZoneKind::Unknown;
    }
    if low.contains("hideout") {
        return ZoneKind::Hideout;
    }
    if low.ends_with("_town")
        || low.contains("_town_")
        || low.contains("town")
        || low.contains("encampment")
        || low.contains("refuge")
        || low.contains("caravan")
        || low.contains("kingsmarch")
        || low.contains("characterselect")
        || low.contains("login")
    {
        return ZoneKind::Town;
    }
    ZoneKind::CombatArea
}

/// Classify a localized display zone name (EN / ZH-CN / ZH-TW) into `ZoneKind`.
pub fn classify_zone_name(name: &str) -> ZoneKind {
    let trimmed = name.trim().trim_end_matches(['.', '。', '!', '！']);
    if trimmed.is_empty() {
        return ZoneKind::Unknown;
    }
    let low = trimmed.to_ascii_lowercase();

    // Hideouts (EN / ZH-CN / ZH-TW)
    if low.contains("hideout")
        || trimmed.contains("藏身处")
        || trimmed.contains("藏身處")
    {
        return ZoneKind::Hideout;
    }

    // PoE 2 Towns & Safe Hubs (Campaign Acts 1–4 + Endgame Refuge)
    let town_tokens_en = [
        "encampment",
        "ardura caravan",
        "ziggurat refuge",
        "kingsmarch",
        "rogue harbour",
        "karui shores",
        "oriath",
    ];
    if town_tokens_en.iter().any(|t| low.contains(t)) {
        return ZoneKind::Town;
    }

    let town_tokens_zh = [
        "营地",
        "營地",
        "商队",
        "商隊",
        "車隊",
        "车队",
        "避难所",
        "避難所",
        "城镇",
        "城鎮",
        "金斯马奇",
        "金斯馬奇",
        "盗贼港湾",
        "盜賊港灣",
        "卡鲁海岸",
        "卡魯海岸",
    ];
    if town_tokens_zh.iter().any(|t| trimmed.contains(t)) {
        return ZoneKind::Town;
    }

    ZoneKind::CombatArea
}

/// Parse one line of PoE 2 `Client.txt` (language-independent engine lines + EN / ZH-CN / ZH-TW).
pub fn parse_client_log_line(line: &str) -> Option<ClientLogEvent> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return None;
    }

    // 1. Language-independent engine line:
    // `... Generating level 79 area "MapLostTowers" with seed 123456`
    if let Some(pos) = trimmed.find("Generating level ") {
        let rest = &trimmed[pos + "Generating level ".len()..];
        if let Some(area_pos) = rest.find(" area \"") {
            let level = rest[..area_pos].trim().parse::<u32>().unwrap_or(0);
            let after_quote = &rest[area_pos + " area \"".len()..];
            if let Some(end_quote) = after_quote.find('"') {
                let area_id = after_quote[..end_quote].trim().to_string();
                if !area_id.is_empty() {
                    return Some(ClientLogEvent::GeneratingArea { level, area_id });
                }
            }
        }
    }

    // 2. Instance server handoff (fires right when clicking a waypoint/portal)
    if trimmed.contains("Connecting to instance server at ") {
        return Some(ClientLogEvent::ConnectingInstance);
    }

    // 3. Zone entry confirmation (EN / Simplified Chinese / Traditional Chinese, ASCII & full-width colons)
    let entered_prefixes = [
        "] : You have entered ",
        "] : 你已进入 ",
        "] : 你已进入",
        "] : 你已经进入 ",
        "] : 你已经进入",
        "] : 你进入了 ",
        "] : 你进入了",
        "] : 已进入 ",
        "] : 已进入",
        "] : 进入了 ",
        "] : 进入了",
        "] : 你已進入 ",
        "] : 你已進入",
        "] : 你已經進入 ",
        "] : 你已經進入",
        "] : 你進入了 ",
        "] : 你進入了",
        "] : 已進入 ",
        "] : 已進入",
        "] : 進入了 ",
        "] : 進入了",
        "]：你已进入",
        "]：你已经进入",
        "]：已进入",
        "]：你已進入",
        "]：已進入",
        " : You have entered ",
        " : 你已进入 ",
        " : 你已进入",
        " : 你已经进入",
        " : 已进入 ",
        " : 已进入",
        " : 你已進入 ",
        " : 你已進入",
        " : 已進入 ",
        " : 已進入",
    ];
    for prefix in entered_prefixes {
        if let Some(idx) = trimmed.find(prefix) {
            let raw_name = &trimmed[idx + prefix.len()..];
            let zone_name = raw_name
                .trim()
                .trim_start_matches([':', '：', '「', '【'])
                .trim_end_matches(['.', '。', '」', '】', '\r', '\n'])
                .trim()
                .to_string();
            if !zone_name.is_empty() {
                return Some(ClientLogEvent::EnteredZone { zone_name });
            }
        }
    }

    // 4. Death / slain announcement (when logged in party/global/system chat)
    if trimmed.contains("] : ") || trimmed.contains(" : ") {
        let slain_markers = [
            " has been slain.",
            "已被击杀",
            "已被擊殺",
            "已被杀死",
            "已被殺死",
            "已阵亡",
            "已陣亡",
        ];
        if slain_markers.iter().any(|m| trimmed.contains(m)) {
            let msg = trimmed
                .rsplit_once(" : ")
                .map(|(_, r)| r.trim().to_string())
                .unwrap_or_else(|| trimmed.to_string());
            return Some(ClientLogEvent::PlayerSlain { message: msg });
        }
    }

    None
}

/// Apply a parsed `ClientLogEvent` into a mutable `ClientLogSnapshot`.
/// Returns `Some(log_message)` when a user-relevant state transition occurred.
fn apply_event(
    snap: &mut ClientLogSnapshot,
    ev: ClientLogEvent,
    loading_started_at: &mut Option<Instant>,
    live_stream: bool,
) -> Option<String> {
    snap.event_count = snap.event_count.saturating_add(1);
    match ev {
        ClientLogEvent::ConnectingInstance => {
            if live_stream {
                if !snap.is_loading {
                    snap.loading_seq = snap.loading_seq.saturating_add(1);
                }
                snap.is_loading = true;
                *loading_started_at = Some(Instant::now());
            }
            snap.last_event = "正在切换实例/过图...".to_string();
            None
        }
        ClientLogEvent::GeneratingArea { level, area_id } => {
            let kind = classify_area_id(&area_id);
            let area_changed = snap.area_id.as_deref() != Some(area_id.as_str());
            snap.area_id = Some(area_id.clone());
            snap.area_level = (level > 0).then_some(level);
            snap.zone_kind = kind;
            if area_changed {
                snap.zone_name.clear();
                snap.zone_generation = snap.zone_generation.saturating_add(1);
            }
            if live_stream {
                if !snap.is_loading || area_changed {
                    snap.loading_seq = snap.loading_seq.saturating_add(1);
                }
                snap.is_loading = true;
                *loading_started_at = Some(Instant::now());
            }
            snap.last_event = format!("加载区域 {} (Lv.{})", area_id, level);
            None
        }
        ClientLogEvent::EnteredZone { zone_name } => {
            snap.is_loading = false;
            *loading_started_at = None;
            let name_kind = classify_zone_name(&zone_name);
            // Prefer explicit Hideout/Town classification from either engine area_id or display name
            let merged_kind = match (snap.zone_kind, name_kind) {
                (_, ZoneKind::Hideout) | (ZoneKind::Hideout, _) => ZoneKind::Hideout,
                (_, ZoneKind::Town) | (ZoneKind::Town, _) => ZoneKind::Town,
                _ => ZoneKind::CombatArea,
            };
            let prev_name = snap.zone_name.clone();
            snap.zone_name = zone_name.clone();
            snap.zone_kind = merged_kind;
            if prev_name != zone_name {
                snap.zone_generation = snap.zone_generation.saturating_add(1);
            }
            snap.last_event = format!("进入 {} [{}]", zone_name, merged_kind.short_label());
            if live_stream {
                let lvl_str = snap
                    .area_level
                    .map(|l| format!(" (Lv.{l})"))
                    .unwrap_or_default();
                Some(format!(
                    "Client.txt: 进入 {zone_name}{lvl_str} [{}]",
                    merged_kind.short_label()
                ))
            } else {
                None
            }
        }
        ClientLogEvent::PlayerSlain { message } => {
            snap.last_event = format!("阵亡播报: {message}");
            if live_stream {
                Some(format!("Client.txt: {message}"))
            } else {
                None
            }
        }
    }
}

/// Automatically discover PoE 2's `Client.txt` log file:
/// 1. Running `Path of Exile 2` window process directory -> `logs/Client.txt`
/// 2. Steam `libraryfolders.vdf` across all configured Steam libraries
/// 3. Common Standalone / Steam / Epic / WeGame paths across drives `C:`..`H:`
/// Picks the candidate with the most recent modification time when multiple exist.
pub fn discover_poe2_client_log() -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();

    // 1. Live running PoE 2 window executable directory (most accurate!)
    if let Some(exe_path) = query_running_poe2_exe_path() {
        if let Some(dir) = exe_path.parent() {
            for name in ["Client.txt", "KakaoClient.txt"] {
                let p = dir.join("logs").join(name);
                if p.is_file() {
                    candidates.push(p);
                }
            }
        }
    }

    // 2. Steam libraryfolders.vdf paths
    let mut steam_roots: Vec<PathBuf> = Vec::new();
    for drive in ['C', 'D', 'E', 'F', 'G', 'H'] {
        for rel in [
            "Program Files (x86)\\Steam",
            "Program Files\\Steam",
            "Steam",
            "SteamLibrary",
        ] {
            let root = PathBuf::from(format!("{drive}:\\{rel}"));
            if root.is_dir() {
                steam_roots.push(root.clone());
                let vdf = root.join("steamapps").join("libraryfolders.vdf");
                if let Ok(text) = std::fs::read_to_string(&vdf) {
                    for lib in parse_steam_library_paths(&text) {
                        steam_roots.push(lib);
                    }
                }
            }
        }
    }

    for root in steam_roots {
        for game_dir in ["Path of Exile 2", "Path of Exile 2 Early Access"] {
            let p = root
                .join("steamapps")
                .join("common")
                .join(game_dir)
                .join("logs")
                .join("Client.txt");
            if p.is_file() {
                candidates.push(p);
            }
        }
    }

    // 3. Common standalone & publisher locations across drives
    for drive in ['C', 'D', 'E', 'F', 'G', 'H'] {
        for rel in [
            "Program Files (x86)\\Grinding Gear Games\\Path of Exile 2\\logs\\Client.txt",
            "Program Files\\Grinding Gear Games\\Path of Exile 2\\logs\\Client.txt",
            "Grinding Gear Games\\Path of Exile 2\\logs\\Client.txt",
            "Games\\Path of Exile 2\\logs\\Client.txt",
            "Path of Exile 2\\logs\\Client.txt",
        ] {
            let p = PathBuf::from(format!("{drive}:\\{rel}"));
            if p.is_file() {
                candidates.push(p);
            }
        }
    }

    if candidates.is_empty() {
        return None;
    }

    // Deduplicate and pick the most recently modified Client.txt
    candidates.sort();
    candidates.dedup();
    candidates
        .into_iter()
        .max_by_key(|p| {
            std::fs::metadata(p)
                .and_then(|m| m.modified())
                .unwrap_or(SystemTime::UNIX_EPOCH)
        })
}

/// Extract library directory paths from Steam's `libraryfolders.vdf`.
fn parse_steam_library_paths(vdf: &str) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for line in vdf.lines() {
        let trimmed = line.trim();
        if !trimmed.starts_with("\"path\"") {
            continue;
        }
        let parts: Vec<&str> = trimmed.split('"').collect();
        if parts.len() >= 4 {
            let raw = parts[3].replace("\\\\", "\\");
            if !raw.is_empty() {
                out.push(PathBuf::from(raw));
            }
        }
    }
    out
}

/// Query the executable path of a running `Path of Exile 2` window using standard read-only Win32 APIs.
fn query_running_poe2_exe_path() -> Option<PathBuf> {
    #[link(name = "user32")]
    unsafe extern "system" {
        fn GetWindowThreadProcessId(hwnd: isize, lpdwprocessid: *mut u32) -> u32;
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn OpenProcess(dwdesiredaccess: u32, binherithandle: i32, dwprocessid: u32) -> isize;
        fn QueryFullProcessImageNameW(
            hprocess: isize,
            dwflags: u32,
            lpexename: *mut u16,
            lpdwsize: *mut u32,
        ) -> i32;
        fn CloseHandle(hobject: isize) -> i32;
    }

    const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;

    let win = Window::from_contains_name("Path of Exile 2").ok()?;
    let hwnd = win.as_raw_hwnd() as isize;
    if hwnd == 0 {
        return None;
    }

    let mut pid: u32 = 0;
    unsafe {
        GetWindowThreadProcessId(hwnd, &mut pid);
    }
    if pid == 0 {
        return None;
    }

    unsafe {
        let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if handle == 0 {
            return None;
        }
        let mut buf = vec![0u16; 1024];
        let mut len = buf.len() as u32;
        let ok = QueryFullProcessImageNameW(handle, 0, buf.as_mut_ptr(), &mut len);
        CloseHandle(handle);
        if ok == 0 || len == 0 {
            return None;
        }
        let path_str = String::from_utf16_lossy(&buf[..len as usize]);
        Some(PathBuf::from(path_str))
    }
}

/// Background file-tailing watcher for PoE 2's `Client.txt`.
pub struct ClientLogWatcher {
    stop_flag: Arc<AtomicBool>,
    reload_flag: Arc<AtomicBool>,
    configured_path: Arc<RwLock<String>>,
    enabled_flag: Arc<AtomicBool>,
    cleared_loading_seq: Arc<AtomicU64>,
    thread: Option<JoinHandle<()>>,
}

impl ClientLogWatcher {
    pub fn spawn(
        initial_enabled: bool,
        initial_path: String,
        snapshot: Arc<RwLock<ClientLogSnapshot>>,
        logs: LogBuffer,
    ) -> Self {
        let stop_flag = Arc::new(AtomicBool::new(false));
        let reload_flag = Arc::new(AtomicBool::new(true));
        let configured_path = Arc::new(RwLock::new(initial_path));
        let enabled_flag = Arc::new(AtomicBool::new(initial_enabled));
        let cleared_loading_seq = Arc::new(AtomicU64::new(0));

        let stop_ref = stop_flag.clone();
        let reload_ref = reload_flag.clone();
        let path_ref = configured_path.clone();
        let enabled_ref = enabled_flag.clone();
        let cleared_ref = cleared_loading_seq.clone();

        let thread = thread::Builder::new()
            .name("poe2-client-log".to_string())
            .spawn(move || {
                watcher_loop(
                    stop_ref,
                    reload_ref,
                    path_ref,
                    enabled_ref,
                    cleared_ref,
                    snapshot,
                    logs,
                );
            })
            .expect("spawn client log watcher");

        Self {
            stop_flag,
            reload_flag,
            configured_path,
            enabled_flag,
            cleared_loading_seq,
            thread: Some(thread),
        }
    }

    /// Shared atomic sequence handle so the control/vision loop can instantly clear `is_loading`
    /// as soon as the gameplay HUD returns on screen (eliminating long post-load stalls).
    pub fn cleared_loading_handle(&self) -> Arc<AtomicU64> {
        self.cleared_loading_seq.clone()
    }

    /// Update enabled state or custom `Client.txt` path at runtime.
    pub fn sync_config(&self, enabled: bool, path: &str) {
        let prev_enabled = self.enabled_flag.swap(enabled, Ordering::AcqRel);
        let mut cur = self.configured_path.write();
        let path_changed = cur.as_str() != path;
        if path_changed {
            *cur = path.to_string();
        }
        drop(cur);
        if prev_enabled != enabled || path_changed {
            self.reload_flag.store(true, Ordering::Release);
        }
    }

    /// Force an immediate re-discovery / reopen of `Client.txt`.
    pub fn trigger_redetect(&self) {
        self.reload_flag.store(true, Ordering::Release);
    }

    pub fn stop(&mut self) {
        self.stop_flag.store(true, Ordering::Release);
        if let Some(h) = self.thread.take() {
            let _ = h.join();
        }
    }
}

impl Drop for ClientLogWatcher {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Open `Client.txt` strictly read-only with full Windows read/write/delete sharing so it never
/// conflicts with a live running Path of Exile 2 client appending to the file.
fn open_log_shared(path: &Path) -> std::io::Result<File> {
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(windows)]
    {
        const FILE_SHARE_ALL: u32 = 0x1 | 0x2 | 0x4;
        opts.share_mode(FILE_SHARE_ALL);
    }
    opts.open(path)
}

fn resolve_target_log_path(configured: &str) -> Option<PathBuf> {
    let trimmed = configured.trim();
    if !trimmed.is_empty() {
        let p = PathBuf::from(trimmed);
        return p.is_file().then_some(p);
    }
    discover_poe2_client_log()
}

fn seed_initial_tail(
    file: &mut File,
    file_len: u64,
    snap: &mut ClientLogSnapshot,
) -> u64 {
    const INITIAL_TAIL_BYTES: u64 = 256 * 1024;
    let start = file_len.saturating_sub(INITIAL_TAIL_BYTES);
    if file.seek(SeekFrom::Start(start)).is_err() {
        return file_len;
    }
    let mut buf = Vec::new();
    if file.read_to_end(&mut buf).is_err() {
        return file_len;
    }
    let text = String::from_utf8_lossy(&buf);
    let mut dummy_load = None;
    // Skip first possibly truncated line when seeking into the middle of a large file
    let lines = text.lines();
    let skip_first = start > 0;
    for (idx, line) in lines.enumerate() {
        if skip_first && idx == 0 {
            continue;
        }
        if let Some(ev) = parse_client_log_line(line) {
            let _ = apply_event(snap, ev, &mut dummy_load, false);
        }
    }
    // Initial scan reflects historical state; do not start stuck in loading
    snap.is_loading = false;
    start + buf.len() as u64
}

fn watcher_loop(
    stop_flag: Arc<AtomicBool>,
    reload_flag: Arc<AtomicBool>,
    configured_path: Arc<RwLock<String>>,
    enabled_flag: Arc<AtomicBool>,
    cleared_loading_seq: Arc<AtomicU64>,
    shared_snap: Arc<RwLock<ClientLogSnapshot>>,
    logs: LogBuffer,
) {
    const POLL_INTERVAL: Duration = Duration::from_millis(100);
    const REDISCOVER_INTERVAL: Duration = Duration::from_secs(5);
    const MAX_LOADING_TIMEOUT: Duration = Duration::from_secs(8);

    let mut active_path: Option<PathBuf> = None;
    let mut file_offset: u64 = 0;
    let mut pending_line = Vec::<u8>::new();
    let mut loading_started_at: Option<Instant> = None;
    let mut last_discover_attempt = Instant::now() - REDISCOVER_INTERVAL;
    let mut local_snap = ClientLogSnapshot::default();

    while !stop_flag.load(Ordering::Acquire) {
        let enabled = enabled_flag.load(Ordering::Acquire);
        local_snap.enabled = enabled;

        if !enabled {
            if active_path.is_some() || local_snap.connected {
                active_path = None;
                pending_line.clear();
                loading_started_at = None;
                local_snap.connected = false;
                local_snap.is_loading = false;
                local_snap.status_text = "已暂停监听".to_string();
                *shared_snap.write() = local_snap.clone();
            }
            thread::sleep(POLL_INTERVAL);
            continue;
        }

        let need_reload = reload_flag.swap(false, Ordering::AcqRel);
        if need_reload
            || (active_path.is_none() && last_discover_attempt.elapsed() >= REDISCOVER_INTERVAL)
        {
            last_discover_attempt = Instant::now();
            let cfg_str = configured_path.read().clone();
            match resolve_target_log_path(&cfg_str) {
                Some(path) => {
                    let changed_path = active_path.as_deref() != Some(path.as_path());
                    if changed_path || need_reload {
                        match open_log_shared(&path) {
                            Ok(mut f) => {
                                let len = f.metadata().map(|m| m.len()).unwrap_or(0);
                                local_snap = ClientLogSnapshot {
                                    enabled: true,
                                    connected: true,
                                    log_path: path.to_string_lossy().to_string(),
                                    status_text: "监听中".to_string(),
                                    ..Default::default()
                                };
                                file_offset = seed_initial_tail(&mut f, len, &mut local_snap);
                                cleared_loading_seq.store(0, Ordering::Release);
                                pending_line.clear();
                                loading_started_at = None;
                                active_path = Some(path.clone());
                                *shared_snap.write() = local_snap.clone();
                                logs.info(format!(
                                    "Client.txt 已连接: {} (当前: {} [{}])",
                                    path.display(),
                                    local_snap.display_zone(),
                                    local_snap.zone_kind.short_label()
                                ));
                            }
                            Err(e) => {
                                local_snap.connected = false;
                                local_snap.status_text = format!("打开失败: {e}");
                                *shared_snap.write() = local_snap.clone();
                            }
                        }
                    }
                }
                None => {
                    active_path = None;
                    local_snap.connected = false;
                    local_snap.is_loading = false;
                    local_snap.status_text = if cfg_str.trim().is_empty() {
                        "等待游戏启动或手动指定 Client.txt".to_string()
                    } else {
                        "指定路径不存在".to_string()
                    };
                    *shared_snap.write() = local_snap.clone();
                }
            }
        }

        // Early-clear `is_loading` when vision confirms the live gameplay HUD has returned,
        // or fall back to safety timeout if no localized enter line was logged.
        if local_snap.is_loading {
            let visually_cleared =
                cleared_loading_seq.load(Ordering::Acquire) >= local_snap.loading_seq
                    && local_snap.loading_seq > 0;
            let timed_out = loading_started_at
                .map(|t0| t0.elapsed() >= MAX_LOADING_TIMEOUT)
                .unwrap_or(false);
            if visually_cleared || timed_out {
                local_snap.is_loading = false;
                loading_started_at = None;
                *shared_snap.write() = local_snap.clone();
            }
        }

        if let Some(path) = active_path.as_ref() {
            if let Ok(mut f) = open_log_shared(path) {
                let len = f.metadata().map(|m| m.len()).unwrap_or(0);
                if len < file_offset {
                    // Log file was truncated or recreated -> restart from byte 0
                    file_offset = 0;
                    pending_line.clear();
                }
                if len > file_offset && f.seek(SeekFrom::Start(file_offset)).is_ok() {
                    let mut chunk = Vec::new();
                    if let Ok(n) = f.read_to_end(&mut chunk) {
                        if n > 0 {
                            file_offset += n as u64;
                            pending_line.extend_from_slice(&chunk);

                            let mut dirty = false;
                            while let Some(nl_pos) = pending_line.iter().position(|&b| b == b'\n') {
                                let line_bytes: Vec<u8> = pending_line.drain(..=nl_pos).collect();
                                let line_str = String::from_utf8_lossy(&line_bytes);
                                if let Some(ev) = parse_client_log_line(&line_str) {
                                    if let Some(log_msg) = apply_event(
                                        &mut local_snap,
                                        ev,
                                        &mut loading_started_at,
                                        true,
                                    ) {
                                        logs.info(log_msg);
                                    }
                                    dirty = true;
                                }
                            }
                            if dirty {
                                *shared_snap.write() = local_snap.clone();
                            }
                        }
                    }
                }
            } else {
                // File temporarily removed -> wait for reconnect
                active_path = None;
                local_snap.connected = false;
                local_snap.status_text = "日志文件已断开，等待重连".to_string();
                *shared_snap.write() = local_snap.clone();
            }
        }

        thread::sleep(POLL_INTERVAL);
    }
}

/// Helper to read the latest zone snapshot from a single file path (useful for tests/diagnostics).
pub fn inspect_log_file_once(path: &Path) -> Option<ClientLogSnapshot> {
    let mut f = open_log_shared(path).ok()?;
    let len = f.metadata().ok()?.len();
    let mut snap = ClientLogSnapshot {
        enabled: true,
        connected: true,
        log_path: path.to_string_lossy().to_string(),
        status_text: "监听中".to_string(),
        ..Default::default()
    };
    let _ = seed_initial_tail(&mut f, len, &mut snap);
    Some(snap)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_english_and_chinese_zone_transitions() {
        let gen_line = r#"2026/05/26 12:00:01 123456 abc [DEBUG Client 42] Generating level 79 area "MapLostTowers" with seed 98765"#;
        assert_eq!(
            parse_client_log_line(gen_line),
            Some(ClientLogEvent::GeneratingArea {
                level: 79,
                area_id: "MapLostTowers".to_string()
            })
        );

        let enter_en = "2026/05/26 12:00:05 123456 abc [INFO Client 42] : You have entered The Clearfell Encampment.";
        assert_eq!(
            parse_client_log_line(enter_en),
            Some(ClientLogEvent::EnteredZone {
                zone_name: "The Clearfell Encampment".to_string()
            })
        );

        let enter_zh_cn = "2026/05/26 12:00:05 123456 abc [INFO Client 42] : 你已进入 皆伐营地。";
        assert_eq!(
            parse_client_log_line(enter_zh_cn),
            Some(ClientLogEvent::EnteredZone {
                zone_name: "皆伐营地".to_string()
            })
        );

        let enter_zh_tw = "2026/05/26 12:00:05 123456 abc [INFO Client 42] : 你已進入阿杜拉車隊。";
        assert_eq!(
            parse_client_log_line(enter_zh_tw),
            Some(ClientLogEvent::EnteredZone {
                zone_name: "阿杜拉車隊".to_string()
            })
        );

        let enter_zh_short = "2026/05/26 12:00:05 123456 abc [INFO Client 42] : 已进入 迷失之塔。";
        assert_eq!(
            parse_client_log_line(enter_zh_short),
            Some(ClientLogEvent::EnteredZone {
                zone_name: "迷失之塔".to_string()
            })
        );

        let enter_zh_fullcolon = "2026/05/26 12:00:05 123456 abc [INFO Client 42]：你已经进入「海岸藏身处」。";
        assert_eq!(
            parse_client_log_line(enter_zh_fullcolon),
            Some(ClientLogEvent::EnteredZone {
                zone_name: "海岸藏身处".to_string()
            })
        );
    }

    #[test]
    fn classifies_towns_hideouts_and_combat_maps_accurately() {
        assert_eq!(classify_area_id("G1_town"), ZoneKind::Town);
        assert_eq!(classify_area_id("G2_town"), ZoneKind::Town);
        assert_eq!(classify_area_id("ZigguratRefuge"), ZoneKind::Town);
        assert_eq!(classify_area_id("HideoutShoreline"), ZoneKind::Hideout);
        assert_eq!(classify_area_id("MapLostTowers"), ZoneKind::CombatArea);
        assert_eq!(classify_area_id("G1_2"), ZoneKind::CombatArea);

        assert_eq!(classify_zone_name("Clearfell Encampment"), ZoneKind::Town);
        assert_eq!(classify_zone_name("Clearfell"), ZoneKind::CombatArea);
        assert_eq!(classify_zone_name("皆伐营地"), ZoneKind::Town);
        assert_eq!(classify_zone_name("神塔避难所"), ZoneKind::Town);
        assert_eq!(classify_zone_name("海岸藏身处"), ZoneKind::Hideout);
        assert_eq!(classify_zone_name("迷失之塔"), ZoneKind::CombatArea);
    }

    #[test]
    fn state_machine_tracks_loading_safe_zone_and_zone_generation() {
        let mut snap = ClientLogSnapshot {
            enabled: true,
            connected: true,
            ..Default::default()
        };
        let mut load_ts = None;

        // 1. Entering Town
        apply_event(
            &mut snap,
            ClientLogEvent::GeneratingArea {
                level: 1,
                area_id: "G1_town".to_string(),
            },
            &mut load_ts,
            true,
        );
        assert!(snap.loading_active());
        assert!(snap.in_safe_zone());
        let gen1 = snap.zone_generation;

        apply_event(
            &mut snap,
            ClientLogEvent::EnteredZone {
                zone_name: "皆伐营地".to_string(),
            },
            &mut load_ts,
            true,
        );
        assert!(!snap.loading_active());
        assert!(snap.in_safe_zone());
        assert_eq!(snap.zone_kind, ZoneKind::Town);

        // 2. Entering Combat Map
        apply_event(
            &mut snap,
            ClientLogEvent::GeneratingArea {
                level: 80,
                area_id: "MapLostTowers".to_string(),
            },
            &mut load_ts,
            true,
        );
        assert!(snap.loading_active());
        assert!(!snap.in_safe_zone());
        assert!(snap.zone_generation > gen1);

        apply_event(
            &mut snap,
            ClientLogEvent::EnteredZone {
                zone_name: "迷失之塔".to_string(),
            },
            &mut load_ts,
            true,
        );
        assert!(!snap.loading_active());
        assert!(!snap.in_safe_zone());
        assert_eq!(snap.zone_kind, ZoneKind::CombatArea);
    }

    #[test]
    fn parses_steam_library_vdf() {
        let vdf = r#"
"libraryfolders"
{
    "0"
    {
        "path"        "C:\\Program Files (x86)\\Steam"
    }
    "1"
    {
        "path"        "F:\\SteamLibrary"
    }
}
"#;
        let libs = parse_steam_library_paths(vdf);
        assert_eq!(libs.len(), 2);
        assert_eq!(libs[0], PathBuf::from(r"C:\Program Files (x86)\Steam"));
        assert_eq!(libs[1], PathBuf::from(r"F:\SteamLibrary"));
    }
}
