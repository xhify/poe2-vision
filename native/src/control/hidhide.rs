use anyhow::{Result, anyhow};
use std::path::{Path, PathBuf};
use std::process::Command;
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
            if let Ok(out) = Command::new(cli).arg("--cloak-state").output() {
                let text = String::from_utf8_lossy(&out.stdout).to_lowercase();
                if text.contains("on") || text.contains("true") || text.contains("enabled") {
                    cloak_enabled = Some(true);
                } else if text.contains("off") || text.contains("false") || text.contains("disabled")
                {
                    cloak_enabled = Some(false);
                }
            }

            if let Ok(exe_path) = std::env::current_exe() {
                let exe_norm = exe_path.to_string_lossy().to_lowercase();
                let exe_name = exe_path
                    .file_name()
                    .map(|n| n.to_string_lossy().to_lowercase())
                    .unwrap_or_default();

                if let Ok(out) = Command::new(cli).arg("--app-list").output() {
                    let text = String::from_utf8_lossy(&out.stdout).to_lowercase();
                    if out.status.success() {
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
        let out = Command::new(cli)
            .args(["--app-reg", &exe.to_string_lossy()])
            .output()?;
        if out.status.success() {
            Ok(format!("已通过 HidHideCLI 注册白名单: {}", exe.display()))
        } else {
            let err = String::from_utf8_lossy(&out.stderr);
            let stdout = String::from_utf8_lossy(&out.stdout);
            Err(anyhow!(
                "HidHideCLI 注册失败（可能需要管理员权限）: {} {}",
                stdout.trim(),
                err.trim()
            ))
        }
    }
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
        None if has_cli => tips.push("ℹ 未能读取 HidHide 白名单状态（可能需管理员权限），建议在 HidHideClient 中确认。".to_string()),
        None => tips.push("ℹ 已检测到 HidHide 驱动，但未找到 HidHideCLI.exe。".to_string()),
    }

    match cloak_enabled {
        Some(true) => tips.push("✔ 设备隐藏开关（Cloaking）已启用：PoE2 将只看到虚拟手柄。".to_string()),
        Some(false) => tips.push("⚠ HidHide 设备隐藏当前未启用：请在 HidHideClient 的 Devices 页勾选实体 P2 手柄并开启隐藏。".to_string()),
        None => tips.push("ℹ 请确认在 HidHideClient 中已勾选需要隐藏的实体 P2 手柄。".to_string()),
    }

    let summary = match (cloak_enabled, self_whitelisted) {
        (Some(true), Some(true)) => "HidHide 就绪（已隐藏且本程序在白名单）".to_string(),
        (Some(true), Some(false)) => "HidHide 已隐藏，但本程序未入白名单".to_string(),
        (Some(false), _) => "HidHide 已安装（隐藏开关未开启）".to_string(),
        _ => "HidHide 驱动已安装（点击打开配置核对）".to_string(),
    };

    (summary, tips)
}
