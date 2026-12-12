use anyhow::{Result, anyhow};
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use crate::control::gamepad_input::poll_all_xinput_slots;

/// `CREATE_NO_WINDOW`: keep console helpers (HidHideCLI / probe) from flashing a terminal window.
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

fn run_hidden(program: &Path, args: &[&str]) -> std::io::Result<Output> {
    Command::new(program)
        .args(args)
        .creation_flags(CREATE_NO_WINDOW)
        .output()
}

/// Result of the "game view" self-test: which XInput slots a NON-whitelisted process can see.
#[derive(Debug, Clone)]
pub struct GameViewReport {
    /// Slots visible to this (whitelisted) program.
    pub self_mask: u8,
    /// Slots visible to the non-whitelisted probe, i.e. what PoE 2 sees.
    pub game_mask: u8,
    pub p1_slot: u32,
    pub p2_slot: u32,
    /// `true` only when the physical P2 pad is hidden from the game but still readable by us.
    pub ok: bool,
    pub verdict: String,
    pub details: Vec<String>,
}

fn mask_label(mask: u8) -> String {
    let slots: Vec<String> = (0..4)
        .filter(|i| mask & (1 << i) != 0)
        .map(|i| format!("#{}", i + 1))
        .collect();
    if slots.is_empty() {
        "无".to_string()
    } else {
        slots.join(" ")
    }
}

/// Run `xinput_probe.exe` (a separate, non-whitelisted image) and compare its XInput view with ours.
///
/// HidHide cloaking is per-process, so this is the only reliable way to verify what PoE 2 actually
/// sees without administrator rights (HidHideCLI queries all require elevation).
pub fn probe_game_view(p1_slot: u32, p2_slot: u32) -> Result<GameViewReport> {
    let exe = std::env::current_exe()?;
    let probe = exe
        .parent()
        .map(|d| d.join("xinput_probe.exe"))
        .filter(|p| p.exists())
        .ok_or_else(|| anyhow!("未找到 xinput_probe.exe（请执行 cargo build --release 一并编译）"))?;

    let out = run_hidden(&probe, &[])?;
    let game_mask: u8 = String::from_utf8_lossy(&out.stdout)
        .trim()
        .parse()
        .map_err(|_| anyhow!("xinput_probe 输出无法解析"))?;

    let self_mask = poll_all_xinput_slots()
        .iter()
        .enumerate()
        .fold(0u8, |m, (i, s)| if s.is_some() { m | (1 << i) } else { m });

    let bit = |slot: u32| if slot < 4 { 1u8 << slot } else { 0 };
    let p2_self = self_mask & bit(p2_slot) != 0;
    let p2_game = game_mask & bit(p2_slot) != 0;
    let p1_distinct = p1_slot != p2_slot;
    let p1_game = game_mask & bit(p1_slot) != 0;

    let mut details = vec![
        format!("本程序可见槽位: {}", mask_label(self_mask)),
        format!("游戏（未入白名单进程）可见槽位: {}", mask_label(game_mask)),
    ];

    let (ok, verdict) = if !p2_self && !p2_game {
        details.push(format!(
            "⚠ 槽位 #{} 当前没有任何手柄：请确认实体 P2 已连接、P2 槽位设置正确，或本程序是否已加入 HidHide 白名单。",
            p2_slot + 1
        ));
        (false, format!("P2 槽位 #{} 无手柄，无法判断", p2_slot + 1))
    } else if p2_game {
        details.push(format!(
            "⚠ 游戏仍能读到实体 P2（槽位 #{}）：在 HidHideClient 的 Devices 页勾选 P2 对应的“Xbox 360 Controller / HID-compliant game controller”，并勾选 Enable device hiding。",
            p2_slot + 1
        ));
        details.push("⚠ 修改后需重新插拔该手柄并重启游戏，已打开的句柄不会被 HidHide 回收。".to_string());
        (false, format!("游戏仍可见实体 P2 手柄（槽位 #{}）", p2_slot + 1))
    } else {
        details.push(format!(
            "✔ 实体 P2（槽位 #{}）已对游戏隐藏，本程序仍可读取。",
            p2_slot + 1
        ));
        (true, "隐藏生效：游戏看不到实体 P2".to_string())
    };

    if p1_distinct && self_mask & bit(p1_slot) != 0 && !p1_game {
        details.push(format!(
            "⚠ P1 手柄（槽位 #{}）也被隐藏了，游戏将读不到 P1：请在 HidHideClient 中取消勾选它。",
            p1_slot + 1
        ));
    }

    Ok(GameViewReport {
        self_mask,
        game_mask,
        p1_slot,
        p2_slot,
        ok,
        verdict,
        details,
    })
}
use windows::Win32::System::Registry::{HKEY_LOCAL_MACHINE, KEY_READ, RegCloseKey, RegOpenKeyExW};
use windows::core::w;

#[derive(Debug, Clone)]
pub struct HidHideStatus {
    pub driver_installed: bool,
    pub cli_path: Option<PathBuf>,
    pub client_gui_path: Option<PathBuf>,
    pub cloak_enabled: Option<bool>,
    pub self_whitelisted: Option<bool>,
    pub summary: String,
    pub guidance: Vec<String>,
}

impl Default for HidHideStatus {
    fn default() -> Self {
        Self::detect()
    }
}

impl HidHideStatus {
    /// Detect HidHide kernel filter driver, CLI/GUI binaries, cloak state, and whitelist status.
    pub fn detect() -> Self {
        let driver_installed = check_hidhide_service_registry();
        let cli_path = find_hidhide_binary("HidHideCLI.exe");
        let client_gui_path = find_hidhide_binary("HidHideClient.exe");

        let mut cloak_enabled = None;
        let mut self_whitelisted = None;

        if let Some(cli) = &cli_path {
            // NOTE: every HidHideCLI query needs administrator rights. Without elevation it prints
            // "Error code 0x0005 ... anonymous-namespace ..." (which contains "on"!), so only accept
            // an exact, successful answer instead of substring guessing.
            if let Ok(out) = run_hidden(cli, &["--cloak-state"]) {
                let text = String::from_utf8_lossy(&out.stdout).trim().to_lowercase();
                if out.status.success() && !text.contains("error") {
                    match text.as_str() {
                        "on" | "true" | "enabled" => cloak_enabled = Some(true),
                        "off" | "false" | "disabled" => cloak_enabled = Some(false),
                        _ => {}
                    }
                }
            }

            if let Ok(exe_path) = std::env::current_exe() {
                let exe_norm = exe_path.to_string_lossy().to_lowercase();
                let exe_name = exe_path
                    .file_name()
                    .map(|n| n.to_string_lossy().to_lowercase())
                    .unwrap_or_default();

                if let Ok(out) = run_hidden(cli, &["--app-list"]) {
                    let text = String::from_utf8_lossy(&out.stdout).to_lowercase();
                    if out.status.success() && !text.contains("error code") {
                        let matched = text.contains(&exe_norm)
                            || (!exe_name.is_empty() && text.contains(&exe_name));
                        self_whitelisted = Some(matched);
                    }
                }
            }
        }

        let (summary, guidance) = build_guidance(
            driver_installed,
            cli_path.is_some(),
            cloak_enabled,
            self_whitelisted,
        );

        Self {
            driver_installed,
            cli_path,
            client_gui_path,
            cloak_enabled,
            self_whitelisted,
            summary,
            guidance,
        }
    }

    pub fn launch_client_gui(&self) -> Result<()> {
        let path = self
            .client_gui_path
            .as_ref()
            .ok_or_else(|| anyhow!("未找到 HidHideClient.exe，请先安装 Nefarius HidHide"))?;
        Command::new(path).spawn()?;
        Ok(())
    }

    pub fn whitelist_current_exe(&self) -> Result<String> {
        let cli = self
            .cli_path
            .as_ref()
            .ok_or_else(|| anyhow!("未找到 HidHideCLI.exe"))?;
        let exe = std::env::current_exe()?;
        let exe_str = exe.to_string_lossy().to_string();
        let out = run_hidden(cli, &["--app-reg", &exe_str])?;
        if out.status.success() && !String::from_utf8_lossy(&out.stdout).contains("Error code") {
            return Ok(format!("已通过 HidHideCLI 注册白名单: {}", exe.display()));
        }

        // HidHide's control device is exclusive: while HidHideClient.exe is open every CLI call fails
        // with 0x0005 even when elevated, so ask the user to close it first instead of prompting UAC.
        if is_process_running("HidHideClient.exe") {
            return Err(anyhow!("HidHideClient 正在运行并独占了 HidHide 控制接口，请先关闭它再注册白名单"));
        }

        // Not elevated: re-run HidHideCLI through a UAC prompt.
        let ps_quote = |s: &str| format!("'{}'", s.replace('\'', "''"));
        let script = format!(
            "$p = Start-Process -FilePath {} -ArgumentList '--app-reg',{} -Verb RunAs -WindowStyle Hidden -Wait -PassThru; exit $p.ExitCode",
            ps_quote(&cli.to_string_lossy()),
            ps_quote(&format!("\"{exe_str}\"")),
        );
        let elevated = Command::new("powershell")
            .args(["-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", &script])
            .creation_flags(CREATE_NO_WINDOW)
            .output()?;
        if elevated.status.success() {
            Ok(format!("已通过管理员权限注册白名单: {}", exe.display()))
        } else {
            Err(anyhow!(
                "HidHideCLI 注册失败（UAC 被取消或无管理员权限）: {}",
                String::from_utf8_lossy(&elevated.stderr).trim()
            ))
        }
    }
}

fn is_process_running(image_name: &str) -> bool {
    Command::new("tasklist")
        .args(["/FI", &format!("IMAGENAME eq {image_name}"), "/NH"])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .map(|o| {
            String::from_utf8_lossy(&o.stdout)
                .to_lowercase()
                .contains(&image_name.to_lowercase())
        })
        .unwrap_or(false)
}

fn check_hidhide_service_registry() -> bool {
    let mut hkey = Default::default();
    let status = unsafe {
        RegOpenKeyExW(
            HKEY_LOCAL_MACHINE,
            w!("SYSTEM\\CurrentControlSet\\Services\\HidHide"),
            Some(0),
            KEY_READ,
            &mut hkey,
        )
    };
    if status.is_ok() {
        unsafe {
            let _ = RegCloseKey(hkey);
        }
        true
    } else {
        false
    }
}

fn find_hidhide_binary(exe_name: &str) -> Option<PathBuf> {
    let candidates = [
        format!("C:\\Program Files\\Nefarius Software Solutions\\HidHide\\x64\\{exe_name}"),
        format!("C:\\Program Files\\Nefarius Software Solutions\\HidHide\\{exe_name}"),
        format!("C:\\Program Files (x86)\\Nefarius Software Solutions\\HidHide\\x64\\{exe_name}"),
    ];
    for c in candidates {
        let p = Path::new(&c);
        if p.exists() {
            return Some(p.to_path_buf());
        }
    }
    None
}

fn build_guidance(
    driver_installed: bool,
    has_cli: bool,
    cloak_enabled: Option<bool>,
    self_whitelisted: Option<bool>,
) -> (String, Vec<String>) {
    if !driver_installed {
        return (
            "未安装 HidHide（存在双输入冲突风险）".to_string(),
            vec![
                "1. 下载安装 Nefarius HidHide，避免 PoE2 同时识别实体 P2 手柄与虚拟手柄。".to_string(),
                "2. 安装后在 Applications 页将本程序 poe2-follower.exe 加入白名单。".to_string(),
                "3. 在 Devices 页勾选实体 P2 手柄并启用 Enable device hiding。".to_string(),
            ],
        );
    }

    let mut tips = Vec::new();
    match self_whitelisted {
        Some(true) => tips.push("✔ 本程序已在 HidHide 白名单中，可正常读取被隐藏的实体手柄。".to_string()),
        Some(false) => tips.push("⚠ 本程序尚未加入 HidHide 白名单：请点击下方按钮注册，否则开启隐藏后本程序也读不到实体手柄。".to_string()),
        None if has_cli => tips.push("ℹ HidHideCLI 查询需要管理员权限，无法直接读取配置；请点击“检测游戏视角”实测游戏能否看到实体 P2。".to_string()),
        None => tips.push("ℹ 已检测到 HidHide 驱动，但未找到 HidHideCLI.exe。".to_string()),
    }

    match cloak_enabled {
        Some(true) => tips.push("✔ 设备隐藏开关（Cloaking）已启用：PoE2 将只看到虚拟手柄。".to_string()),
        Some(false) => tips.push("⚠ HidHide 设备隐藏当前未启用：请在 HidHideClient 的 Devices 页勾选实体 P2 手柄并开启隐藏。".to_string()),
        None => tips.push("ℹ 请在 HidHideClient 中勾选实体 P2 手柄（不要勾 P1），并开启 Enable device hiding。".to_string()),
    }

    let summary = match (cloak_enabled, self_whitelisted) {
        (Some(true), Some(true)) => "HidHide 就绪（已隐藏且本程序在白名单）".to_string(),
        (Some(true), Some(false)) => "HidHide 已隐藏，但本程序未入白名单".to_string(),
        (Some(false), _) => "HidHide 已安装（隐藏开关未开启）".to_string(),
        _ => "HidHide 驱动已安装（配置未知，请检测游戏视角）".to_string(),
    };

    (summary, tips)
}
