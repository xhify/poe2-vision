use crate::config::{FlaskButton, SkillButton, SprintButton};
use crate::control::gamepad_input::PhysicalGamepadState;
use crate::state::LogBuffer;
use std::time::{Duration, Instant};
use vigem_client::{Client, TargetId, XButtons, XGamepad, Xbox360Wired};

/// Pure-Rust ViGEmBus virtual Xbox 360 gamepad wrapper with automatic reconnection.
pub struct VirtualGamepad {
    target: Option<Xbox360Wired<Client>>,
    last_reconnect_attempt: Instant,
    reconnect_count: u32,
    status_text: String,
    logs: LogBuffer,
}

impl VirtualGamepad {
    pub fn new(logs: LogBuffer) -> Self {
        let mut vg = Self {
            target: None,
            last_reconnect_attempt: Instant::now() - Duration::from_secs(10),
            reconnect_count: 0,
            status_text: "正在连接 ViGEmBus...".to_string(),
            logs,
        };
        vg.try_connect();
        vg
    }

    pub fn is_connected(&self) -> bool {
        self.target.is_some()
    }

    pub fn status(&self) -> &str {
        &self.status_text
    }

    pub fn try_connect(&mut self) -> bool {
        self.last_reconnect_attempt = Instant::now();
        match Client::connect() {
            Ok(client) => {
                let mut target = Xbox360Wired::new(client, TargetId::XBOX360_WIRED);
                if let Err(e) = target.plugin() {
                    self.status_text = format!("虚拟手柄插入失败: {e}");
                    self.logs.error(self.status_text.clone());
                    self.target = None;
                    return false;
                }
                if let Err(e) = target.wait_ready() {
                    self.status_text = format!("虚拟手柄未就绪: {e}");
                    self.logs.error(self.status_text.clone());
                    self.target = None;
                    return false;
                }
                self.target = Some(target);
                self.status_text = "虚拟 Xbox 360 手柄已连接".to_string();
                self.logs.info(self.status_text.clone());
                true
            }
            Err(e) => {
                self.reconnect_count += 1;
                self.status_text = format!("ViGEmBus 未连接: {e}");
                if self.reconnect_count <= 2 {
                    self.logs.error(format!(
                        "无法连接 ViGEmBus 驱动 ({e})，请确认已安装 ViGEmBus 驱动"
                    ));
                }
                self.target = None;
                false
            }
        }
    }

    /// Push left stick + passthrough physical buttons/triggers/right-stick (or mirrored radial/sync
    /// right-stick override) + optional auto-sprint hold button + optional support skill button
    /// (with optional LT bar modifier) + optional auto-flask button + mirrored menu/sync buttons/triggers.
    #[allow(clippy::too_many_arguments)]
    pub fn update(
        &mut self,
        left_x: i16,
        left_y: i16,
        right_stick_override: Option<(i16, i16)>,
        physical: Option<PhysicalGamepadState>,
        sprint_hold: Option<SprintButton>,
        skill_hold: Option<SkillButton>,
        skill_hold_lt: bool,
        flask_hold: Option<FlaskButton>,
        extra_buttons: u16,
        extra_lt: u8,
        extra_rt: u8,
    ) -> bool {
        if self.target.is_none() {
            if self.last_reconnect_attempt.elapsed() >= Duration::from_secs(2) {
                self.try_connect();
            }
            return false;
        }

        let (mut buttons, mut lt, mut rt, mut rx, mut ry) = match physical {
            Some(phy) => (phy.buttons, phy.lt, phy.rt, phy.rx, phy.ry),
            None => (0, 0, 0, 0, 0),
        };

        if let Some((orx, ory)) = right_stick_override {
            rx = orx;
            ry = ory;
        }

        buttons |= extra_buttons;
        lt = lt.max(extra_lt);
        rt = rt.max(extra_rt);

        if let Some(sb) = sprint_hold {
            match sb {
                SprintButton::Lt => lt = 255,
                SprintButton::Rt => rt = 255,
                other => buttons |= other.button_mask(),
            }
        }

        if skill_hold_lt {
            lt = 255;
        }

        if let Some(kb) = skill_hold {
            match kb {
                SkillButton::Lt => lt = 255,
                SkillButton::Rt => rt = 255,
                other => buttons |= other.button_mask(),
            }
        }

        if let Some(fb) = flask_hold {
            match fb {
                FlaskButton::Lt => lt = 255,
                FlaskButton::Rt => rt = 255,
                other => buttons |= other.button_mask(),
            }
        }

        let report = XGamepad {
            buttons: XButtons { raw: buttons },
            left_trigger: lt,
            right_trigger: rt,
            thumb_lx: left_x,
            thumb_ly: left_y,
            thumb_rx: rx,
            thumb_ry: ry,
        };

        if let Some(target) = self.target.as_mut() {
            match target.update(&report) {
                Ok(()) => true,
                Err(e) => {
                    self.status_text = format!("虚拟手柄断连: {e}");
                    self.logs.warn(format!("ViGEm 更新失败，准备重连: {e}"));
                    self.target = None;
                    false
                }
            }
        } else {
            false
        }
    }

    pub fn reset_neutral(&mut self) {
        if let Some(target) = self.target.as_mut() {
            let _ = target.update(&XGamepad::default());
        }
    }
}

impl Drop for VirtualGamepad {
    fn drop(&mut self) {
        self.reset_neutral();
    }
}
