use std::ffi::c_void;
use std::mem::size_of;
use std::ptr::{addr_of_mut, null_mut};
use std::sync::Once;

use super::ffi::{
    AttachThreadInput, BringWindowToTop, DisableProcessWindowsGhostingFn, FreeLibrary,
    GetCurrentThreadId, GetDpiForWindowFn, GetForegroundWindow, GetModuleHandleW, GetProcAddress,
    GetRawInputData, GetWindowThreadProcessId, Hmodule, Hwnd, LoadLibraryW, Lparam, RawInputHeader,
    RawInputMousePacket, SetActiveWindow, SetFocus, SetForegroundWindow,
    SetProcessDpiAwarenessContextFn, SetWindowPos, ShowWindow, Uint, XInputGetStateFn, XInputState,
    HWND_NOTOPMOST, HWND_TOPMOST, MOUSE_MOVE_ABSOLUTE, RID_INPUT, RIM_TYPEMOUSE, SWP_NOMOVE,
    SWP_NOSIZE, SWP_SHOWWINDOW, SW_SHOW, XINPUT_GAMEPAD_A, XINPUT_GAMEPAD_B,
    XINPUT_GAMEPAD_LEFT_SHOULDER, XINPUT_GAMEPAD_RIGHT_SHOULDER, XINPUT_GAMEPAD_X,
    XINPUT_GAMEPAD_Y,
};
use super::{GamepadAxis, GamepadButton, KeyCode, MouseButton, RawInputState};

#[derive(Clone, Copy, Debug)]
pub(super) enum QueuedEvent {
    KeyDown(KeyCode),
    KeyUp(KeyCode),
    Char(char),
    CursorPos(f32, f32),
    CursorLeft,
    MouseDown(MouseButton),
    MouseUp(MouseButton),
    MouseDelta(f32, f32),
    MouseWheel(f32),
    ReleaseAll,
}

pub(super) fn decode_mouse_lparam(l_param: Lparam) -> (f32, f32) {
    let x = (l_param as usize & 0xFFFF) as u16 as i16;
    let y = ((l_param as usize >> 16) & 0xFFFF) as u16 as i16;
    (f32::from(x), f32::from(y))
}

pub(super) fn encode_wide_nul(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

#[allow(clippy::too_many_lines)]
pub(super) fn map_vk_to_keycode(vk: usize, l_param: Lparam) -> Option<KeyCode> {
    let scancode = ((l_param as usize) >> 16) & 0xFF;
    let extended = ((l_param as usize) & (1 << 24)) != 0;
    match vk {
        0x41 => Some(KeyCode::KeyA),
        0x42 => Some(KeyCode::KeyB),
        0x43 => Some(KeyCode::KeyC),
        0x44 => Some(KeyCode::KeyD),
        0x45 => Some(KeyCode::KeyE),
        0x46 => Some(KeyCode::KeyF),
        0x47 => Some(KeyCode::KeyG),
        0x48 => Some(KeyCode::KeyH),
        0x49 => Some(KeyCode::KeyI),
        0x4A => Some(KeyCode::KeyJ),
        0x4B => Some(KeyCode::KeyK),
        0x4C => Some(KeyCode::KeyL),
        0x4D => Some(KeyCode::KeyM),
        0x4E => Some(KeyCode::KeyN),
        0x4F => Some(KeyCode::KeyO),
        0x50 => Some(KeyCode::KeyP),
        0x51 => Some(KeyCode::KeyQ),
        0x52 => Some(KeyCode::KeyR),
        0x53 => Some(KeyCode::KeyS),
        0x54 => Some(KeyCode::KeyT),
        0x55 => Some(KeyCode::KeyU),
        0x56 => Some(KeyCode::KeyV),
        0x57 => Some(KeyCode::KeyW),
        0x58 => Some(KeyCode::KeyX),
        0x59 => Some(KeyCode::KeyY),
        0x5A => Some(KeyCode::KeyZ),
        0x30 => Some(KeyCode::Digit0),
        0x31 => Some(KeyCode::Digit1),
        0x32 => Some(KeyCode::Digit2),
        0x33 => Some(KeyCode::Digit3),
        0x34 => Some(KeyCode::Digit4),
        0x35 => Some(KeyCode::Digit5),
        0x36 => Some(KeyCode::Digit6),
        0x37 => Some(KeyCode::Digit7),
        0x38 => Some(KeyCode::Digit8),
        0x39 => Some(KeyCode::Digit9),
        0x60 => Some(KeyCode::Numpad0),
        0x61 => Some(KeyCode::Numpad1),
        0x62 => Some(KeyCode::Numpad2),
        0x63 => Some(KeyCode::Numpad3),
        0x64 => Some(KeyCode::Numpad4),
        0x65 => Some(KeyCode::Numpad5),
        0x66 => Some(KeyCode::Numpad6),
        0x67 => Some(KeyCode::Numpad7),
        0x68 => Some(KeyCode::Numpad8),
        0x69 => Some(KeyCode::Numpad9),
        0x6A => Some(KeyCode::NumpadMultiply),
        0x6B => Some(KeyCode::NumpadAdd),
        0x6D => Some(KeyCode::NumpadSubtract),
        0x6E => Some(KeyCode::NumpadDecimal),
        0x6F => Some(KeyCode::NumpadDivide),
        0x70 => Some(KeyCode::F1),
        0x71 => Some(KeyCode::F2),
        0x72 => Some(KeyCode::F3),
        0x73 => Some(KeyCode::F4),
        0x74 => Some(KeyCode::F5),
        0x75 => Some(KeyCode::F6),
        0x76 => Some(KeyCode::F7),
        0x77 => Some(KeyCode::F8),
        0x78 => Some(KeyCode::F9),
        0x79 => Some(KeyCode::F10),
        0x7A => Some(KeyCode::F11),
        0x7B => Some(KeyCode::F12),
        0x26 => Some(KeyCode::ArrowUp),
        0x28 => Some(KeyCode::ArrowDown),
        0x25 => Some(KeyCode::ArrowLeft),
        0x27 => Some(KeyCode::ArrowRight),
        0x24 => Some(KeyCode::Home),
        0x23 => Some(KeyCode::End),
        0x21 => Some(KeyCode::PageUp),
        0x22 => Some(KeyCode::PageDown),
        0x2D => Some(KeyCode::Insert),
        0x2E => Some(KeyCode::Delete),
        0x08 => Some(KeyCode::Backspace),
        0x09 => Some(KeyCode::Tab),
        0x0D => Some(if extended {
            KeyCode::NumpadEnter
        } else {
            KeyCode::Enter
        }),
        0x20 => Some(KeyCode::Space),
        0x10 => Some(if scancode == 0x36 {
            KeyCode::ShiftRight
        } else {
            KeyCode::ShiftLeft
        }),
        0xA0 => Some(KeyCode::ShiftLeft),
        0xA1 => Some(KeyCode::ShiftRight),
        0x11 => Some(if extended {
            KeyCode::ControlRight
        } else {
            KeyCode::ControlLeft
        }),
        0xA2 => Some(KeyCode::ControlLeft),
        0xA3 => Some(KeyCode::ControlRight),
        0x12 => Some(if extended {
            KeyCode::AltRight
        } else {
            KeyCode::AltLeft
        }),
        0xA4 => Some(KeyCode::AltLeft),
        0xA5 => Some(KeyCode::AltRight),
        0x13 => Some(KeyCode::Pause),
        0x14 => Some(KeyCode::CapsLock),
        0x90 => Some(KeyCode::NumLock),
        0x91 => Some(KeyCode::ScrollLock),
        0xBA => Some(KeyCode::Semicolon),
        0xBB => Some(KeyCode::Equal),
        0xBC => Some(KeyCode::Comma),
        0xBD => Some(KeyCode::Minus),
        0xBE => Some(KeyCode::Period),
        0xBF => Some(KeyCode::Slash),
        0xC0 => Some(KeyCode::Backquote),
        0xDB => Some(KeyCode::BracketLeft),
        0xDC => Some(KeyCode::Backslash),
        0xDD => Some(KeyCode::BracketRight),
        0xDE => Some(KeyCode::Quote),
        0x1B => Some(KeyCode::Escape),
        _ => None,
    }
}

pub(super) fn enable_per_monitor_dpi_v2() {
    let user32_name = encode_wide_nul("user32.dll");
    // SAFETY: `user32_name` is a NUL-terminated UTF-16 string; `user32.dll` is already mapped.
    let user32 = unsafe { GetModuleHandleW(user32_name.as_ptr()) };
    if user32 != 0 {
        // SAFETY: Static NUL-terminated ASCII symbol name queried on valid module handle.
        let proc_ptr = unsafe { GetProcAddress(user32, c"SetProcessDpiAwarenessContext".as_ptr()) };
        if !proc_ptr.is_null() {
            // SAFETY: `SetProcessDpiAwarenessContext` has `extern "system" fn(isize) -> Bool` signature;
            // `-4isize` corresponds to `DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2`.
            unsafe {
                let set_dpi: SetProcessDpiAwarenessContextFn = std::mem::transmute(proc_ptr);
                let _ = set_dpi(-4);
            }
        }
    }
}

pub(super) fn disable_windows_ghosting() {
    static DISABLE_GHOSTING: Once = Once::new();
    DISABLE_GHOSTING.call_once(|| {
        let user32_name = encode_wide_nul("user32.dll");
        // SAFETY: `user32_name` is NUL-terminated UTF-16; `user32.dll` is already loaded.
        let user32 = unsafe { GetModuleHandleW(user32_name.as_ptr()) };
        if user32 != 0 {
            // SAFETY: Static NUL-terminated ASCII symbol queried on `user32.dll`.
            let proc_ptr =
                unsafe { GetProcAddress(user32, c"DisableProcessWindowsGhosting".as_ptr()) };
            if !proc_ptr.is_null() {
                // SAFETY: `DisableProcessWindowsGhosting` takes no arguments and prevents DWM
                // from replacing the game window with a white "Not Responding" ghost window
                // (`AppHangB1`) during heavy initial shader compilation or asset loading.
                unsafe {
                    let disable_fn: DisableProcessWindowsGhostingFn = std::mem::transmute(proc_ptr);
                    disable_fn();
                }
            }
        }
    });
}

pub(super) fn focus_and_raise_window(hwnd: Hwnd) {
    if hwnd == 0 {
        return;
    }
    // SAFETY: Attaches thread input briefly when launched from a foreground terminal so Windows
    // grants foreground activation to the newly opened game window without requiring Alt-Tab.
    unsafe {
        let fg = GetForegroundWindow();
        let cur_tid = GetCurrentThreadId();
        let fg_tid = if fg != 0 && fg != hwnd {
            GetWindowThreadProcessId(fg, null_mut())
        } else {
            0
        };
        let attached =
            fg_tid != 0 && fg_tid != cur_tid && AttachThreadInput(fg_tid, cur_tid, 1) != 0;
        let _ = ShowWindow(hwnd, SW_SHOW);
        let _ = SetWindowPos(
            hwnd,
            HWND_TOPMOST,
            0,
            0,
            0,
            0,
            SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW,
        );
        let _ = SetWindowPos(
            hwnd,
            HWND_NOTOPMOST,
            0,
            0,
            0,
            0,
            SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW,
        );
        let _ = BringWindowToTop(hwnd);
        let _ = SetForegroundWindow(hwnd);
        let _ = SetActiveWindow(hwnd);
        let _ = SetFocus(hwnd);
        if attached {
            let _ = AttachThreadInput(fg_tid, cur_tid, 0);
        }
    }
}

pub(super) fn query_window_dpi_percent(hwnd: Hwnd) -> u16 {
    let user32_name = encode_wide_nul("user32.dll");
    // SAFETY: `user32_name` is NUL-terminated UTF-16.
    let user32 = unsafe { GetModuleHandleW(user32_name.as_ptr()) };
    if user32 != 0 {
        // SAFETY: Static NUL-terminated ASCII symbol queried on `user32.dll`.
        let proc_ptr = unsafe { GetProcAddress(user32, c"GetDpiForWindow".as_ptr()) };
        if !proc_ptr.is_null() {
            // SAFETY: `GetDpiForWindow` takes `HWND` and returns DPI (`96` = 100%).
            let dpi = unsafe {
                let get_dpi: GetDpiForWindowFn = std::mem::transmute(proc_ptr);
                get_dpi(hwnd)
            };
            if dpi > 0 {
                return ((dpi * 100 + 48) / 96) as u16;
            }
        }
    }
    100
}

pub(super) fn read_raw_mouse_delta(l_param: Lparam) -> Option<(f32, f32)> {
    let mut raw_buf = [0u8; 64];
    let mut size = raw_buf.len() as Uint;
    // SAFETY: `raw_buf` is a 64-byte stack buffer, sufficient for `RawInputMousePacket`.
    let copied = unsafe {
        GetRawInputData(
            l_param,
            RID_INPUT,
            raw_buf.as_mut_ptr().cast::<c_void>(),
            addr_of_mut!(size),
            size_of::<RawInputHeader>() as Uint,
        )
    };
    if copied != u32::MAX && (copied as usize) >= size_of::<RawInputMousePacket>() {
        // SAFETY: `copied >= size_of::<RawInputMousePacket>()` and `read_unaligned` handles alignment.
        let pkt =
            unsafe { std::ptr::read_unaligned(raw_buf.as_ptr().cast::<RawInputMousePacket>()) };
        if pkt.header.dw_type == RIM_TYPEMOUSE && (pkt.mouse.us_flags & MOUSE_MOVE_ABSOLUTE) == 0 {
            return Some((pkt.mouse.l_last_x as f32, pkt.mouse.l_last_y as f32));
        }
    }
    None
}

pub(super) struct XInputLoader {
    module: Hmodule,
    get_state: Option<XInputGetStateFn>,
}

impl XInputLoader {
    pub(super) fn load() -> Self {
        for dll in ["xinput1_4.dll", "xinput9_1_0.dll"] {
            let wide = encode_wide_nul(dll);
            // SAFETY: `wide` is NUL-terminated UTF-16.
            let module = unsafe { LoadLibraryW(wide.as_ptr()) };
            if module != 0 {
                // SAFETY: Static NUL-terminated symbol queried on valid `HMODULE`.
                let proc_ptr = unsafe { GetProcAddress(module, c"XInputGetState".as_ptr()) };
                if !proc_ptr.is_null() {
                    // SAFETY: `XInputGetState` matches `XInputGetStateFn` signature.
                    let get_state: XInputGetStateFn = unsafe { std::mem::transmute(proc_ptr) };
                    return Self {
                        module,
                        get_state: Some(get_state),
                    };
                }
                // SAFETY: Releases module handle when symbol lookup fails.
                unsafe {
                    let _ = FreeLibrary(module);
                }
            }
        }
        Self {
            module: 0,
            get_state: None,
        }
    }

    pub(super) fn poll_first_connected(&self, out_input: &mut RawInputState) {
        let Some(get_state) = self.get_state else {
            return;
        };
        for user_idx in 0..4u32 {
            let mut state = XInputState::default();
            // SAFETY: `state` is a valid stack `XInputState` struct.
            let res = unsafe { get_state(user_idx, addr_of_mut!(state)) };
            if res == 0 {
                let gp = state.gamepad;
                let norm_stick = |v: i16| -> f32 {
                    if v < 0 {
                        f32::from(v) / 32_768.0
                    } else {
                        f32::from(v) / 32_767.0
                    }
                };
                out_input.set_gamepad_axis(GamepadAxis::LeftStickX, norm_stick(gp.s_thumb_lx));
                out_input.set_gamepad_axis(GamepadAxis::LeftStickY, norm_stick(gp.s_thumb_ly));
                out_input.set_gamepad_axis(GamepadAxis::RightStickX, norm_stick(gp.s_thumb_rx));
                out_input.set_gamepad_axis(GamepadAxis::RightStickY, norm_stick(gp.s_thumb_ry));
                out_input.set_gamepad_axis(
                    GamepadAxis::LeftTrigger,
                    f32::from(gp.b_left_trigger) / 255.0,
                );
                out_input.set_gamepad_axis(
                    GamepadAxis::RightTrigger,
                    f32::from(gp.b_right_trigger) / 255.0,
                );

                for (mask, btn) in [
                    (XINPUT_GAMEPAD_A, GamepadButton::South),
                    (XINPUT_GAMEPAD_B, GamepadButton::East),
                    (XINPUT_GAMEPAD_X, GamepadButton::West),
                    (XINPUT_GAMEPAD_Y, GamepadButton::North),
                    (XINPUT_GAMEPAD_LEFT_SHOULDER, GamepadButton::LeftShoulder),
                    (XINPUT_GAMEPAD_RIGHT_SHOULDER, GamepadButton::RightShoulder),
                ] {
                    if (gp.w_buttons & mask) != 0 {
                        out_input.press_gamepad_button(btn);
                    } else {
                        out_input.release_gamepad_button(btn);
                    }
                }
                break;
            }
        }
    }
}

impl Drop for XInputLoader {
    fn drop(&mut self) {
        if self.module != 0 {
            // SAFETY: `self.module` was returned by `LoadLibraryW` and is freed once on drop.
            unsafe {
                let _ = FreeLibrary(self.module);
            }
        }
    }
}
