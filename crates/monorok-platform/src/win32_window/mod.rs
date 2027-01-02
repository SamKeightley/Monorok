//! Audited Win32 desktop windowing (`PLAT-001`), Per-Monitor V2 DPI scaling, `WM_INPUT` raw mouse
//! deltas, keyboard scancode/virtual-key & `WM_CHAR` text events (`PLAT-002`, `PLAT-004`), and
//! dynamic `XInput1_4` gamepad polling (`PLAT-003`).

use monorok_input::{GamepadAxis, GamepadButton, KeyCode, MouseButton, RawInputState};

use crate::WindowConfig;

/// Real OS desktop window handle (`PLAT-001`..`PLAT-003`) wrapping Win32 `HWND`, Per-Monitor V2
/// DPI scaling, `WM_INPUT` raw mouse deltas, and `XInput1_4` gamepad state.
pub struct Win32Window {
    inner: imp::PlatformWindowInner,
}

impl std::fmt::Debug for Win32Window {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Win32Window")
            .field("hwnd", &self.hwnd())
            .field("client_size", &self.client_size())
            .field("dpi_scale_percent", &self.dpi_scale_percent())
            .finish()
    }
}

impl Win32Window {
    /// Creates a real OS window (`visible = false` keeps automated CI tests off-screen).
    ///
    /// # Errors
    /// Returns an actionable error string if the OS refuses window creation.
    pub fn create(config: &WindowConfig, visible: bool) -> Result<Self, String> {
        Ok(Self {
            inner: imp::PlatformWindowInner::create(config, visible)?,
        })
    }

    #[must_use]
    pub fn hinstance(&self) -> usize {
        self.inner.hinstance()
    }

    #[must_use]
    pub fn hwnd(&self) -> usize {
        self.inner.hwnd()
    }

    #[must_use]
    pub fn client_size(&self) -> (u32, u32) {
        self.inner.client_size()
    }

    #[must_use]
    pub fn is_minimized(&self) -> bool {
        self.inner.is_minimized()
    }

    #[must_use]
    pub fn dpi_scale_percent(&self) -> u16 {
        self.inner.dpi_scale_percent()
    }

    pub fn request_close(&mut self) {
        self.inner.request_close();
    }

    /// Locks/confines and hides the OS cursor inside the window client area (`FPS` / `6-DOF` flight).
    pub fn set_cursor_locked(&mut self, locked: bool) {
        self.inner.set_cursor_locked(locked);
    }

    #[must_use]
    pub fn is_cursor_locked(&self) -> bool {
        self.inner.is_cursor_locked()
    }

    /// Hides or shows the OS cursor inside the client area without locking mouse movement (for RTS/custom cursors).
    pub fn set_cursor_visible(&mut self, visible: bool) {
        self.inner.set_cursor_visible(visible);
    }

    #[must_use]
    pub fn is_cursor_visible(&self) -> bool {
        self.inner.is_cursor_visible()
    }

    /// Toggles borderless fullscreen mode (`Alt+Enter`) at runtime.
    pub fn set_borderless_fullscreen(&mut self, fullscreen: bool) {
        self.inner.set_borderless_fullscreen(fullscreen);
    }

    #[must_use]
    pub fn is_borderless_fullscreen(&self) -> bool {
        self.inner.is_borderless_fullscreen()
    }

    /// Updates the OS window title bar text dynamically at runtime.
    pub fn set_title(&self, title: &str) {
        self.inner.set_title(title);
    }

    /// Raises and focuses the OS window when visible.
    pub fn focus_window(&self) {
        self.inner.focus_window();
    }

    /// Pumps OS keepalive/paint messages during heavy synchronous loading without losing input events.
    pub fn pump_keepalive(&mut self) {
        self.inner.pump_keepalive();
    }

    /// Enqueues a synthetic virtual-key press (`WM_KEYDOWN` on Windows) for deterministic testing.
    pub fn post_synthetic_key_down(&mut self, vk_code: u16) {
        self.inner.post_synthetic_key_down(vk_code);
    }

    /// Enqueues a synthetic character input (`WM_CHAR` on Windows) for deterministic testing.
    pub fn post_synthetic_char(&mut self, ch: char) {
        self.inner.post_synthetic_char(ch);
    }

    /// Enqueues a synthetic left-click at client coordinates `(x, y)` (`WM_MOUSEMOVE` + `WM_LBUTTONDOWN`).
    pub fn post_synthetic_mouse_click(&mut self, x: i16, y: i16) {
        self.inner.post_synthetic_mouse_click(x, y);
    }

    /// Pumps the OS window message loop + `XInput` state into `out_input`.
    /// Returns `false` once the window has been closed.
    pub fn pump_messages(&mut self, out_input: &mut RawInputState) -> bool {
        self.inner.pump_messages(out_input)
    }
}

#[cfg(target_os = "windows")]
mod ffi;
#[cfg(target_os = "windows")]
mod input;
#[cfg(target_os = "windows")]
mod windows;
#[cfg(target_os = "windows")]
mod wndproc;

#[cfg(target_os = "windows")]
use windows as imp;

#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "linux")]
use linux as imp;

#[cfg(not(any(target_os = "windows", target_os = "linux")))]
mod stub;
#[cfg(not(any(target_os = "windows", target_os = "linux")))]
use stub as imp;

#[cfg(all(test, target_os = "windows"))]
mod tests {
    use super::imp::RawMouse;
    use std::mem::{offset_of, size_of};

    #[test]
    fn win32_raw_mouse_layout_matches_winuser_abi() {
        assert_eq!(size_of::<RawMouse>(), 24);
        assert_eq!(offset_of!(RawMouse, us_flags), 0);
        assert_eq!(offset_of!(RawMouse, _pad0), 2);
        assert_eq!(offset_of!(RawMouse, us_button_flags), 4);
        assert_eq!(offset_of!(RawMouse, us_button_data), 6);
        assert_eq!(offset_of!(RawMouse, ul_raw_buttons), 8);
        assert_eq!(offset_of!(RawMouse, l_last_x), 12);
        assert_eq!(offset_of!(RawMouse, l_last_y), 16);
        assert_eq!(offset_of!(RawMouse, ul_extra_information), 20);
    }
}
