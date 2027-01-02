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
mod imp {
    use std::ffi::c_void;
    use std::mem::{size_of, zeroed};
    use std::ptr::{addr_of, addr_of_mut, null, null_mut};
    use std::sync::Once;

    use super::{GamepadAxis, GamepadButton, KeyCode, MouseButton, RawInputState, WindowConfig};

    type Hwnd = isize;
    type Hinstance = isize;
    type Hmodule = isize;
    type Hicon = isize;
    type Hcursor = isize;
    type Hbrush = isize;
    type Lresult = isize;
    type Wparam = usize;
    type Lparam = isize;
    type Uint = u32;
    type Dword = u32;
    type Atom = u16;
    type Bool = i32;

    const CS_HREDRAW: Uint = 0x0002;
    const CS_VREDRAW: Uint = 0x0001;
    const WS_OVERLAPPEDWINDOW: Dword = 0x00CF_0000;
    const WS_POPUP: Dword = 0x8000_0000;
    const WS_VISIBLE: Dword = 0x1000_0000;
    const CW_USEDEFAULT: i32 = -2_147_483_648;
    const SW_SHOW: i32 = 5;
    const PM_REMOVE: Uint = 0x0001;
    const GWL_STYLE: i32 = -16;
    const GWLP_USERDATA: i32 = -21;
    const IDC_ARROW: *const u16 = 32_512 as *const u16;
    const HTCLIENT: usize = 1;
    const TME_LEAVE: Dword = 0x0000_0002;
    const SM_CXSCREEN: i32 = 0;
    const SM_CYSCREEN: i32 = 1;
    const HWND_TOPMOST: Hwnd = -1;
    const HWND_NOTOPMOST: Hwnd = -2;
    const SWP_NOSIZE: Uint = 0x0001;
    const SWP_NOMOVE: Uint = 0x0002;
    const SWP_NOZORDER: Uint = 0x0004;
    const SWP_NOACTIVATE: Uint = 0x0010;
    const SWP_FRAMECHANGED: Uint = 0x0020;
    const SWP_SHOWWINDOW: Uint = 0x0040;
    const SIZE_MINIMIZED: Wparam = 1;

    const WM_DESTROY: Uint = 0x0002;
    const WM_SIZE: Uint = 0x0005;
    const WM_KILLFOCUS: Uint = 0x0008;
    const WM_CLOSE: Uint = 0x0010;
    const WM_QUIT: Uint = 0x0012;
    const WM_ERASEBKGND: Uint = 0x0014;
    const WM_SETCURSOR: Uint = 0x0020;
    const WM_INPUT: Uint = 0x00FF;
    const WM_KEYDOWN: Uint = 0x0100;
    const WM_KEYUP: Uint = 0x0101;
    const WM_CHAR: Uint = 0x0102;
    const WM_SYSKEYDOWN: Uint = 0x0104;
    const WM_SYSKEYUP: Uint = 0x0105;
    const WM_MOUSEMOVE: Uint = 0x0200;
    const WM_LBUTTONDOWN: Uint = 0x0201;
    const WM_LBUTTONUP: Uint = 0x0202;
    const WM_RBUTTONDOWN: Uint = 0x0204;
    const WM_RBUTTONUP: Uint = 0x0205;
    const WM_MBUTTONDOWN: Uint = 0x0207;
    const WM_MBUTTONUP: Uint = 0x0208;
    const WM_MOUSEWHEEL: Uint = 0x020A;
    const WM_XBUTTONDOWN: Uint = 0x020B;
    const WM_XBUTTONUP: Uint = 0x020C;
    const WM_MOUSELEAVE: Uint = 0x02A3;
    const WM_DPICHANGED: Uint = 0x02E0;

    const RID_INPUT: Uint = 0x1000_0003;
    const RIM_TYPEMOUSE: Dword = 0;
    const MOUSE_MOVE_ABSOLUTE: u16 = 0x0001;

    const XINPUT_GAMEPAD_A: u16 = 0x1000;
    const XINPUT_GAMEPAD_B: u16 = 0x2000;
    const XINPUT_GAMEPAD_X: u16 = 0x4000;
    const XINPUT_GAMEPAD_Y: u16 = 0x8000;
    const XINPUT_GAMEPAD_LEFT_SHOULDER: u16 = 0x0100;
    const XINPUT_GAMEPAD_RIGHT_SHOULDER: u16 = 0x0200;

    type WndProcFn = unsafe extern "system" fn(Hwnd, Uint, Wparam, Lparam) -> Lresult;
    type SetProcessDpiAwarenessContextFn = unsafe extern "system" fn(isize) -> Bool;
    type DisableProcessWindowsGhostingFn = unsafe extern "system" fn();
    type GetDpiForWindowFn = unsafe extern "system" fn(Hwnd) -> Uint;
    type XInputGetStateFn = unsafe extern "system" fn(Dword, *mut XInputState) -> Dword;

    #[repr(C)]
    struct WndClassExW {
        cb_size: Uint,
        style: Uint,
        lpfn_wnd_proc: Option<WndProcFn>,
        cb_cls_extra: i32,
        cb_wnd_extra: i32,
        h_instance: Hinstance,
        h_icon: Hicon,
        h_cursor: Hcursor,
        hbr_background: Hbrush,
        lpsz_menu_name: *const u16,
        lpsz_class_name: *const u16,
        h_icon_sm: Hicon,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Point {
        x: i32,
        y: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Rect {
        left: i32,
        top: i32,
        right: i32,
        bottom: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Msg {
        hwnd: Hwnd,
        message: Uint,
        w_param: Wparam,
        l_param: Lparam,
        time: Dword,
        pt: Point,
        l_private: Dword,
    }

    #[repr(C)]
    struct TrackMouseEventDesc {
        cb_size: Dword,
        dw_flags: Dword,
        hwnd_track: Hwnd,
        dw_hover_time: Dword,
    }

    #[repr(C)]
    struct RawInputDevice {
        usage_page: u16,
        usage: u16,
        flags: Dword,
        hwnd_target: Hwnd,
    }

    #[repr(C)]
    struct RawInputHeader {
        dw_type: Dword,
        dw_size: Dword,
        h_device: isize,
        w_param: Wparam,
    }

    #[repr(C)]
    pub(super) struct RawMouse {
        pub(super) us_flags: u16,
        pub(super) _pad0: u16,
        pub(super) us_button_flags: u16,
        pub(super) us_button_data: u16,
        pub(super) ul_raw_buttons: u32,
        pub(super) l_last_x: i32,
        pub(super) l_last_y: i32,
        pub(super) ul_extra_information: u32,
    }

    #[repr(C)]
    struct RawInputMousePacket {
        header: RawInputHeader,
        mouse: RawMouse,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct XInputGamepad {
        w_buttons: u16,
        b_left_trigger: u8,
        b_right_trigger: u8,
        s_thumb_lx: i16,
        s_thumb_ly: i16,
        s_thumb_rx: i16,
        s_thumb_ry: i16,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct XInputState {
        dw_packet_number: Dword,
        gamepad: XInputGamepad,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetModuleHandleW(lp_module_name: *const u16) -> Hmodule;
        fn LoadLibraryW(lp_lib_file_name: *const u16) -> Hmodule;
        fn FreeLibrary(h_lib_module: Hmodule) -> Bool;
        fn GetProcAddress(h_module: Hmodule, lp_proc_name: *const std::ffi::c_char) -> *mut c_void;
        fn GetCurrentThreadId() -> Dword;
    }

    #[link(name = "gdi32")]
    unsafe extern "system" {
        fn CreateSolidBrush(color: Dword) -> Hbrush;
    }

    #[link(name = "user32")]
    unsafe extern "system" {
        fn RegisterClassExW(lpwcx: *const WndClassExW) -> Atom;
        fn CreateWindowExW(
            dw_ex_style: Dword,
            lp_class_name: *const u16,
            lp_window_name: *const u16,
            dw_style: Dword,
            x: i32,
            y: i32,
            n_width: i32,
            n_height: i32,
            h_wnd_parent: Hwnd,
            h_menu: isize,
            h_instance: Hinstance,
            lp_param: *mut c_void,
        ) -> Hwnd;
        fn DestroyWindow(h_wnd: Hwnd) -> Bool;
        fn ShowWindow(h_wnd: Hwnd, n_cmd_show: i32) -> Bool;
        fn SetForegroundWindow(h_wnd: Hwnd) -> Bool;
        fn GetForegroundWindow() -> Hwnd;
        fn GetWindowThreadProcessId(h_wnd: Hwnd, lpdw_process_id: *mut Dword) -> Dword;
        fn AttachThreadInput(id_attach: Dword, id_attach_to: Dword, f_attach: Bool) -> Bool;
        fn BringWindowToTop(h_wnd: Hwnd) -> Bool;
        fn SetActiveWindow(h_wnd: Hwnd) -> Hwnd;
        fn SetFocus(h_wnd: Hwnd) -> Hwnd;
        fn FillRect(h_dc: isize, lprc: *const Rect, hbr: Hbrush) -> i32;
        fn DefWindowProcW(h_wnd: Hwnd, msg: Uint, w_param: Wparam, l_param: Lparam) -> Lresult;
        fn PeekMessageW(
            lp_msg: *mut Msg,
            h_wnd: Hwnd,
            w_msg_filter_min: Uint,
            w_msg_filter_max: Uint,
            w_remove_msg: Uint,
        ) -> Bool;
        fn TranslateMessage(lp_msg: *const Msg) -> Bool;
        fn DispatchMessageW(lp_msg: *const Msg) -> Lresult;
        fn PostMessageW(h_wnd: Hwnd, msg: Uint, w_param: Wparam, l_param: Lparam) -> Bool;
        fn SetWindowLongPtrW(h_wnd: Hwnd, n_index: i32, dw_new_long: isize) -> isize;
        fn GetWindowLongPtrW(h_wnd: Hwnd, n_index: i32) -> isize;
        fn AdjustWindowRectEx(
            lp_rect: *mut Rect,
            dw_style: Dword,
            b_menu: Bool,
            dw_ex_style: Dword,
        ) -> Bool;
        fn LoadCursorW(h_instance: Hinstance, lp_cursor_name: *const u16) -> Hcursor;
        fn RegisterRawInputDevices(
            p_raw_input_devices: *const RawInputDevice,
            ui_num_devices: Uint,
            cb_size: Uint,
        ) -> Bool;
        fn GetRawInputData(
            h_raw_input: isize,
            ui_command: Uint,
            p_data: *mut c_void,
            pcb_size: *mut Uint,
            cb_size_header: Uint,
        ) -> Uint;
        fn SetWindowTextW(h_wnd: Hwnd, lp_string: *const u16) -> Bool;
        fn GetClientRect(h_wnd: Hwnd, lp_rect: *mut Rect) -> Bool;
        fn ClientToScreen(h_wnd: Hwnd, lp_point: *mut Point) -> Bool;
        fn ClipCursor(lp_rect: *const Rect) -> Bool;
        fn ShowCursor(b_show: Bool) -> i32;
        fn SetCursor(h_cursor: Hcursor) -> Hcursor;
        fn TrackMouseEvent(lp_event_track: *mut TrackMouseEventDesc) -> Bool;
        fn GetSystemMetrics(n_index: i32) -> i32;
        fn GetWindowRect(h_wnd: Hwnd, lp_rect: *mut Rect) -> Bool;
        fn SetWindowPos(
            h_wnd: Hwnd,
            h_wnd_insert_after: Hwnd,
            x: i32,
            y: i32,
            cx: i32,
            cy: i32,
            u_flags: Uint,
        ) -> Bool;
    }

    #[derive(Clone, Copy, Debug)]
    enum QueuedEvent {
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

    fn decode_mouse_lparam(l_param: Lparam) -> (f32, f32) {
        let x = (l_param as usize & 0xFFFF) as u16 as i16;
        let y = ((l_param as usize >> 16) & 0xFFFF) as u16 as i16;
        (f32::from(x), f32::from(y))
    }

    #[allow(clippy::struct_excessive_bools)]
    struct WindowCallbackState {
        width: u32,
        height: u32,
        minimized: bool,
        dpi_scale_percent: u16,
        close_requested: bool,
        visible: bool,
        cursor_locked: bool,
        cursor_visible: bool,
        tracking_mouse_leave: bool,
        dark_brush: Hbrush,
        events: Vec<QueuedEvent>,
    }

    fn encode_wide_nul(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    #[allow(clippy::too_many_lines)]
    fn map_vk_to_keycode(vk: usize, l_param: Lparam) -> Option<KeyCode> {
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

    fn enable_per_monitor_dpi_v2() {
        let user32_name = encode_wide_nul("user32.dll");
        // SAFETY: `user32_name` is a NUL-terminated UTF-16 string; `user32.dll` is already mapped.
        let user32 = unsafe { GetModuleHandleW(user32_name.as_ptr()) };
        if user32 != 0 {
            // SAFETY: Static NUL-terminated ASCII symbol name queried on valid module handle.
            let proc_ptr =
                unsafe { GetProcAddress(user32, c"SetProcessDpiAwarenessContext".as_ptr()) };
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

    fn disable_windows_ghosting() {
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
                        let disable_fn: DisableProcessWindowsGhostingFn =
                            std::mem::transmute(proc_ptr);
                        disable_fn();
                    }
                }
            }
        });
    }

    fn focus_and_raise_window(hwnd: Hwnd) {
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

    fn query_window_dpi_percent(hwnd: Hwnd) -> u16 {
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

    fn read_raw_mouse_delta(l_param: Lparam) -> Option<(f32, f32)> {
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
            if pkt.header.dw_type == RIM_TYPEMOUSE
                && (pkt.mouse.us_flags & MOUSE_MOVE_ABSOLUTE) == 0
            {
                return Some((pkt.mouse.l_last_x as f32, pkt.mouse.l_last_y as f32));
            }
        }
        None
    }

    #[allow(clippy::too_many_lines)]
    unsafe extern "system" fn monorok_wnd_proc(
        hwnd: Hwnd,
        msg: Uint,
        w_param: Wparam,
        l_param: Lparam,
    ) -> Lresult {
        // SAFETY: `hwnd` is a valid window handle passed by Windows `DispatchMessageW`.
        let user_ptr =
            unsafe { GetWindowLongPtrW(hwnd, GWLP_USERDATA) } as *mut WindowCallbackState;
        if !user_ptr.is_null() {
            match msg {
                WM_CLOSE | WM_DESTROY => {
                    // SAFETY: Scoped non-reentrant mutation of `WindowCallbackState`.
                    unsafe {
                        (*user_ptr).close_requested = true;
                    }
                    return 0;
                }
                WM_SIZE => {
                    let w = (l_param as usize & 0xFFFF) as u32;
                    let h = ((l_param as usize >> 16) & 0xFFFF) as u32;
                    // SAFETY: Scoped non-reentrant mutation of `WindowCallbackState`.
                    unsafe {
                        let state = &mut *user_ptr;
                        if w_param == SIZE_MINIMIZED || w == 0 || h == 0 {
                            state.minimized = true;
                        } else {
                            state.minimized = false;
                            state.width = w;
                            state.height = h;
                        }
                    }
                    return 0;
                }
                WM_DPICHANGED => {
                    let new_dpi = (w_param & 0xFFFF) as u32;
                    if new_dpi > 0 {
                        // SAFETY: Scoped mutation dropped before invoking `SetWindowPos`.
                        unsafe {
                            (*user_ptr).dpi_scale_percent = ((new_dpi * 100 + 48) / 96) as u16;
                        }
                    }
                    if l_param != 0 {
                        // SAFETY: Win32 guarantees `l_param` in `WM_DPICHANGED` points to the
                        // OS-suggested `RECT`; no `&mut WindowCallbackState` borrow is live
                        // during `SetWindowPos` so re-entrant `WM_SIZE` cannot alias.
                        unsafe {
                            let suggested = *(l_param as *const Rect);
                            let _ = SetWindowPos(
                                hwnd,
                                0,
                                suggested.left,
                                suggested.top,
                                suggested.right - suggested.left,
                                suggested.bottom - suggested.top,
                                SWP_NOZORDER | SWP_NOACTIVATE,
                            );
                        }
                    }
                    return 0;
                }
                WM_ERASEBKGND => {
                    // SAFETY: Copies primitive fields and drops borrow before Win32 calls.
                    let (dark_brush, width, height) = unsafe {
                        let state = &*user_ptr;
                        (state.dark_brush, state.width, state.height)
                    };
                    if dark_brush != 0 && w_param != 0 {
                        let mut rc = Rect {
                            left: 0,
                            top: 0,
                            right: width as i32,
                            bottom: height as i32,
                        };
                        // SAFETY: Fills client background with dark obsidian brush prior to swapchain presentation.
                        unsafe {
                            let _ = GetClientRect(hwnd, addr_of_mut!(rc));
                            let _ = FillRect(w_param as isize, addr_of!(rc), dark_brush);
                        }
                    }
                    return 1;
                }
                WM_SETCURSOR => {
                    // SAFETY: Copies `cursor_visible` and drops borrow before calling `SetCursor`.
                    let cursor_visible = unsafe { (*user_ptr).cursor_visible };
                    if !cursor_visible && (l_param as usize & 0xFFFF) == HTCLIENT {
                        // SAFETY: Hides the OS cursor inside the client area so custom software/GPU cursors render cleanly.
                        unsafe {
                            let _ = SetCursor(0);
                        }
                        return 1;
                    }
                }
                WM_KILLFOCUS => {
                    // SAFETY: Updates queued events and cursor-lock flag, then drops borrow before Win32 calls.
                    let release_cursor = unsafe {
                        let state = &mut *user_ptr;
                        state.events.push(QueuedEvent::ReleaseAll);
                        if state.cursor_locked && state.visible {
                            state.cursor_locked = false;
                            true
                        } else {
                            state.cursor_locked = false;
                            false
                        }
                    };
                    if release_cursor {
                        // SAFETY: Releases active cursor confinement/hiding when the window loses focus.
                        unsafe {
                            let _ = ClipCursor(null());
                            let _ = ShowCursor(1);
                        }
                    }
                    return 0;
                }
                WM_KEYDOWN => {
                    if let Some(kc) = map_vk_to_keycode(w_param, l_param) {
                        // SAFETY: Scoped non-reentrant push to event queue.
                        unsafe {
                            (*user_ptr).events.push(QueuedEvent::KeyDown(kc));
                        }
                    }
                    return 0;
                }
                WM_SYSKEYDOWN => {
                    if let Some(kc) = map_vk_to_keycode(w_param, l_param) {
                        // SAFETY: Scoped non-reentrant push dropped before forwarding to `DefWindowProcW`.
                        unsafe {
                            (*user_ptr).events.push(QueuedEvent::KeyDown(kc));
                        }
                    }
                    // Forward `Alt+F4`, `Alt+Space`, and other system accelerators to `DefWindowProcW`.
                }
                WM_KEYUP | WM_SYSKEYUP => {
                    if let Some(kc) = map_vk_to_keycode(w_param, l_param) {
                        // SAFETY: Scoped non-reentrant push to event queue.
                        unsafe {
                            (*user_ptr).events.push(QueuedEvent::KeyUp(kc));
                        }
                    }
                    return 0;
                }
                WM_CHAR => {
                    if let Some(ch) = char::from_u32(w_param as u32) {
                        if !ch.is_control() {
                            // SAFETY: Scoped non-reentrant push to event queue.
                            unsafe {
                                (*user_ptr).events.push(QueuedEvent::Char(ch));
                            }
                        }
                    }
                    return 0;
                }
                WM_MOUSEMOVE => {
                    // SAFETY: Checks and updates tracking flag before invoking `TrackMouseEvent`.
                    let need_track = unsafe {
                        let state = &mut *user_ptr;
                        if state.tracking_mouse_leave {
                            false
                        } else {
                            state.tracking_mouse_leave = true;
                            true
                        }
                    };
                    if need_track {
                        let mut tme = TrackMouseEventDesc {
                            cb_size: size_of::<TrackMouseEventDesc>() as Dword,
                            dw_flags: TME_LEAVE,
                            hwnd_track: hwnd,
                            dw_hover_time: 0,
                        };
                        // SAFETY: `tme` is a valid stack `TRACKMOUSEEVENT` requesting `WM_MOUSELEAVE` for `hwnd`.
                        unsafe {
                            let _ = TrackMouseEvent(addr_of_mut!(tme));
                        }
                    }
                    let (cx, cy) = decode_mouse_lparam(l_param);
                    // SAFETY: Scoped non-reentrant push to event queue.
                    unsafe {
                        (*user_ptr).events.push(QueuedEvent::CursorPos(cx, cy));
                    }
                    return 0;
                }
                WM_MOUSELEAVE => {
                    // SAFETY: Scoped non-reentrant mutation of `WindowCallbackState`.
                    unsafe {
                        let state = &mut *user_ptr;
                        state.tracking_mouse_leave = false;
                        state.events.push(QueuedEvent::CursorLeft);
                    }
                    return 0;
                }
                WM_LBUTTONDOWN => {
                    let (cx, cy) = decode_mouse_lparam(l_param);
                    // SAFETY: Scoped non-reentrant push to event queue.
                    unsafe {
                        let state = &mut *user_ptr;
                        state.events.push(QueuedEvent::CursorPos(cx, cy));
                        state.events.push(QueuedEvent::MouseDown(MouseButton::Left));
                    }
                    return 0;
                }
                WM_LBUTTONUP => {
                    let (cx, cy) = decode_mouse_lparam(l_param);
                    // SAFETY: Scoped non-reentrant push to event queue.
                    unsafe {
                        let state = &mut *user_ptr;
                        state.events.push(QueuedEvent::CursorPos(cx, cy));
                        state.events.push(QueuedEvent::MouseUp(MouseButton::Left));
                    }
                    return 0;
                }
                WM_RBUTTONDOWN => {
                    let (cx, cy) = decode_mouse_lparam(l_param);
                    // SAFETY: Scoped non-reentrant push to event queue.
                    unsafe {
                        let state = &mut *user_ptr;
                        state.events.push(QueuedEvent::CursorPos(cx, cy));
                        state
                            .events
                            .push(QueuedEvent::MouseDown(MouseButton::Right));
                    }
                    return 0;
                }
                WM_RBUTTONUP => {
                    let (cx, cy) = decode_mouse_lparam(l_param);
                    // SAFETY: Scoped non-reentrant push to event queue.
                    unsafe {
                        let state = &mut *user_ptr;
                        state.events.push(QueuedEvent::CursorPos(cx, cy));
                        state.events.push(QueuedEvent::MouseUp(MouseButton::Right));
                    }
                    return 0;
                }
                WM_MBUTTONDOWN => {
                    // SAFETY: Scoped non-reentrant push to event queue.
                    unsafe {
                        (*user_ptr)
                            .events
                            .push(QueuedEvent::MouseDown(MouseButton::Middle));
                    }
                    return 0;
                }
                WM_MBUTTONUP => {
                    // SAFETY: Scoped non-reentrant push to event queue.
                    unsafe {
                        (*user_ptr)
                            .events
                            .push(QueuedEvent::MouseUp(MouseButton::Middle));
                    }
                    return 0;
                }
                WM_XBUTTONDOWN => {
                    let xbtn = (w_param >> 16) & 0xFFFF;
                    let mb = if xbtn == 2 {
                        MouseButton::Forward
                    } else {
                        MouseButton::Back
                    };
                    // SAFETY: Scoped non-reentrant push to event queue.
                    unsafe {
                        (*user_ptr).events.push(QueuedEvent::MouseDown(mb));
                    }
                    return 1;
                }
                WM_XBUTTONUP => {
                    let xbtn = (w_param >> 16) & 0xFFFF;
                    let mb = if xbtn == 2 {
                        MouseButton::Forward
                    } else {
                        MouseButton::Back
                    };
                    // SAFETY: Scoped non-reentrant push to event queue.
                    unsafe {
                        (*user_ptr).events.push(QueuedEvent::MouseUp(mb));
                    }
                    return 1;
                }
                WM_MOUSEWHEEL => {
                    let wheel_delta = ((w_param >> 16) & 0xFFFF) as i16;
                    // SAFETY: Scoped non-reentrant push to event queue.
                    unsafe {
                        (*user_ptr)
                            .events
                            .push(QueuedEvent::MouseWheel(f32::from(wheel_delta) / 120.0));
                    }
                    return 0;
                }
                WM_INPUT => {
                    if let Some((dx, dy)) = read_raw_mouse_delta(l_param) {
                        // SAFETY: Scoped non-reentrant push after `GetRawInputData` completed.
                        unsafe {
                            (*user_ptr).events.push(QueuedEvent::MouseDelta(dx, dy));
                        }
                    }
                    return 0;
                }
                _ => {}
            }
        }
        // SAFETY: Forwards unhandled messages to Windows default window procedure with no live
        // Rust borrow of `WindowCallbackState`.
        unsafe { DefWindowProcW(hwnd, msg, w_param, l_param) }
    }

    struct XInputLoader {
        module: Hmodule,
        get_state: Option<XInputGetStateFn>,
    }

    impl XInputLoader {
        fn load() -> Self {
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

        fn poll_first_connected(&self, out_input: &mut RawInputState) {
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

    pub(super) struct PlatformWindowInner {
        hinstance: Hinstance,
        hwnd: Hwnd,
        state_ptr: *mut WindowCallbackState,
        xinput: XInputLoader,
        visible: bool,
        borderless_fullscreen: bool,
        windowed_rect: Rect,
    }

    static REGISTER_CLASS: Once = Once::new();
    static DARK_BG_BRUSH: std::sync::OnceLock<Hbrush> = std::sync::OnceLock::new();

    impl PlatformWindowInner {
        #[allow(clippy::too_many_lines)]
        pub(super) fn create(config: &WindowConfig, visible: bool) -> Result<Self, String> {
            enable_per_monitor_dpi_v2();
            if visible {
                disable_windows_ghosting();
            }
            // SAFETY: Passing `null()` returns the current process `HINSTANCE`.
            let hinstance = unsafe { GetModuleHandleW(null()) };
            let class_name = encode_wide_nul("MonorokEngineWindowClass");
            // SAFETY: Creates process-lifetime solid obsidian `HBRUSH` (`#0E1012` in `0x00BBGGRR`).
            let dark_brush =
                *DARK_BG_BRUSH.get_or_init(|| unsafe { CreateSolidBrush(0x0012_100E) });

            REGISTER_CLASS.call_once(|| {
                // SAFETY: `IDC_ARROW` is a standard system cursor resource constant.
                let cursor = unsafe { LoadCursorW(0, IDC_ARROW) };
                let wc = WndClassExW {
                    cb_size: size_of::<WndClassExW>() as Uint,
                    style: CS_HREDRAW | CS_VREDRAW,
                    lpfn_wnd_proc: Some(monorok_wnd_proc),
                    cb_cls_extra: 0,
                    cb_wnd_extra: 0,
                    h_instance: hinstance,
                    h_icon: 0,
                    h_cursor: cursor,
                    hbr_background: dark_brush,
                    lpsz_menu_name: null(),
                    lpsz_class_name: class_name.as_ptr(),
                    h_icon_sm: 0,
                };
                // SAFETY: `wc` is fully initialized with valid function pointer and class name.
                unsafe {
                    let _ = RegisterClassExW(addr_of!(wc));
                }
            });

            let style = if config.borderless_fullscreen {
                WS_POPUP
            } else {
                WS_OVERLAPPEDWINDOW
            };
            let mut rect = Rect {
                left: 0,
                top: 0,
                right: config.width.max(64) as i32,
                bottom: config.height.max(64) as i32,
            };
            // SAFETY: `rect` is a valid stack `Rect`.
            unsafe {
                let _ = AdjustWindowRectEx(addr_of_mut!(rect), style, 0, 0);
            }

            let title_wide = encode_wide_nul(&config.title);
            let (init_x, init_y) = if config.borderless_fullscreen {
                (0, 0)
            } else {
                (CW_USEDEFAULT, CW_USEDEFAULT)
            };
            // SAFETY: Class is registered, strings are NUL-terminated UTF-16, parent/menu are null.
            let hwnd = unsafe {
                CreateWindowExW(
                    0,
                    class_name.as_ptr(),
                    title_wide.as_ptr(),
                    style,
                    init_x,
                    init_y,
                    rect.right - rect.left,
                    rect.bottom - rect.top,
                    0,
                    0,
                    hinstance,
                    null_mut(),
                )
            };
            if hwnd == 0 {
                return Err("Win32 CreateWindowExW failed to create desktop window".to_string());
            }

            let dpi_scale_percent = query_window_dpi_percent(hwnd);
            let cb_state = Box::new(WindowCallbackState {
                width: config.width.max(64),
                height: config.height.max(64),
                minimized: false,
                dpi_scale_percent,
                close_requested: false,
                visible,
                cursor_locked: false,
                cursor_visible: true,
                tracking_mouse_leave: false,
                dark_brush,
                events: Vec::with_capacity(32),
            });
            let state_ptr = Box::into_raw(cb_state);
            // SAFETY: `hwnd` is valid and `state_ptr` lives until `Drop` clears `GWLP_USERDATA`.
            unsafe {
                let _ = SetWindowLongPtrW(hwnd, GWLP_USERDATA, state_ptr as isize);
            }

            let raw_mouse = RawInputDevice {
                usage_page: 0x01,
                usage: 0x02,
                flags: 0,
                hwnd_target: hwnd,
            };
            // SAFETY: `raw_mouse` is a valid stack `RawInputDevice` targeting `hwnd`.
            unsafe {
                let _ = RegisterRawInputDevices(
                    addr_of!(raw_mouse),
                    1,
                    size_of::<RawInputDevice>() as Uint,
                );
            }

            let mut windowed_rect = Rect {
                left: 100,
                top: 100,
                right: 100 + (rect.right - rect.left),
                bottom: 100 + (rect.bottom - rect.top),
            };
            if config.borderless_fullscreen {
                let mut wr = Rect {
                    left: 0,
                    top: 0,
                    right: config.width.max(64) as i32,
                    bottom: config.height.max(64) as i32,
                };
                // SAFETY: Computes centered `WS_OVERLAPPEDWINDOW` restore rect when starting fullscreen.
                unsafe {
                    let _ = AdjustWindowRectEx(addr_of_mut!(wr), WS_OVERLAPPEDWINDOW, 0, 0);
                    let sw = GetSystemMetrics(SM_CXSCREEN).max(64);
                    let sh = GetSystemMetrics(SM_CYSCREEN).max(64);
                    let ww = wr.right - wr.left;
                    let wh = wr.bottom - wr.top;
                    let ox = (sw - ww).max(0) / 2;
                    let oy = (sh - wh).max(0) / 2;
                    windowed_rect = Rect {
                        left: ox,
                        top: oy,
                        right: ox + ww,
                        bottom: oy + wh,
                    };
                }
            } else {
                // SAFETY: Queries initial window bounds for `hwnd`.
                unsafe {
                    let _ = GetWindowRect(hwnd, addr_of_mut!(windowed_rect));
                }
            }

            if visible {
                // SAFETY: `hwnd` and `state_ptr` are valid for the newly created window.
                unsafe {
                    if config.borderless_fullscreen {
                        let sw = GetSystemMetrics(SM_CXSCREEN).max(64);
                        let sh = GetSystemMetrics(SM_CYSCREEN).max(64);
                        let _ =
                            SetWindowPos(hwnd, 0, 0, 0, sw, sh, SWP_NOZORDER | SWP_FRAMECHANGED);
                    }
                    let _ = ShowWindow(hwnd, SW_SHOW);
                    focus_and_raise_window(hwnd);
                    let mut rc = Rect {
                        left: 0,
                        top: 0,
                        right: 0,
                        bottom: 0,
                    };
                    if GetClientRect(hwnd, addr_of_mut!(rc)) != 0 {
                        let cw = (rc.right - rc.left).max(64) as u32;
                        let ch = (rc.bottom - rc.top).max(64) as u32;
                        (*state_ptr).width = cw;
                        (*state_ptr).height = ch;
                    }
                }
            }

            Ok(Self {
                hinstance,
                hwnd,
                state_ptr,
                xinput: XInputLoader::load(),
                visible,
                borderless_fullscreen: config.borderless_fullscreen,
                windowed_rect,
            })
        }

        pub(super) fn is_cursor_locked(&self) -> bool {
            // SAFETY: `self.state_ptr` is valid for the lifetime of `self`.
            unsafe { (*self.state_ptr).cursor_locked }
        }

        pub(super) fn set_cursor_locked(&mut self, locked: bool) {
            // SAFETY: Updates `cursor_locked` in a narrow scope dropped before Win32 calls.
            let changed = unsafe {
                let s = &mut *self.state_ptr;
                if s.cursor_locked == locked {
                    false
                } else {
                    s.cursor_locked = locked;
                    true
                }
            };
            if !changed {
                return;
            }
            if self.visible && self.hwnd != 0 {
                // SAFETY: Confines and hides OS cursor only on visible interactive windows so
                // headless automated tests never steal the desktop cursor.
                unsafe {
                    if locked {
                        let mut rc = Rect {
                            left: 0,
                            top: 0,
                            right: 0,
                            bottom: 0,
                        };
                        if GetClientRect(self.hwnd, addr_of_mut!(rc)) != 0 {
                            let mut tl = Point {
                                x: rc.left,
                                y: rc.top,
                            };
                            let mut br = Point {
                                x: rc.right,
                                y: rc.bottom,
                            };
                            let _ = ClientToScreen(self.hwnd, addr_of_mut!(tl));
                            let _ = ClientToScreen(self.hwnd, addr_of_mut!(br));
                            let screen_rc = Rect {
                                left: tl.x,
                                top: tl.y,
                                right: br.x,
                                bottom: br.y,
                            };
                            let _ = ClipCursor(addr_of!(screen_rc));
                        }
                        let _ = ShowCursor(0);
                    } else {
                        let _ = ClipCursor(null());
                        let _ = ShowCursor(1);
                    }
                }
            }
        }

        pub(super) fn is_cursor_visible(&self) -> bool {
            // SAFETY: `self.state_ptr` is valid for the lifetime of `self`.
            unsafe { (*self.state_ptr).cursor_visible }
        }

        pub(super) fn set_cursor_visible(&mut self, visible: bool) {
            // SAFETY: Updates `cursor_visible` in a narrow scope dropped before Win32 calls.
            let changed = unsafe {
                let s = &mut *self.state_ptr;
                if s.cursor_visible == visible {
                    false
                } else {
                    s.cursor_visible = visible;
                    true
                }
            };
            if !changed {
                return;
            }
            if self.visible && self.hwnd != 0 {
                // SAFETY: Updates cursor immediately on visible interactive windows without touching global ShowCursor reference count.
                unsafe {
                    if visible {
                        let arrow = LoadCursorW(0, IDC_ARROW);
                        let _ = SetCursor(arrow);
                    } else {
                        let _ = SetCursor(0);
                    }
                }
            }
        }

        pub(super) const fn is_borderless_fullscreen(&self) -> bool {
            self.borderless_fullscreen
        }

        pub(super) fn set_borderless_fullscreen(&mut self, fullscreen: bool) {
            if self.borderless_fullscreen == fullscreen || self.hwnd == 0 {
                return;
            }
            self.borderless_fullscreen = fullscreen;
            if !self.visible {
                return;
            }
            // SAFETY: Toggles `WS_POPUP` vs `WS_OVERLAPPEDWINDOW` and repositions `self.hwnd` cleanly.
            unsafe {
                if fullscreen {
                    let _ = GetWindowRect(self.hwnd, addr_of_mut!(self.windowed_rect));
                    let sw = GetSystemMetrics(SM_CXSCREEN).max(64);
                    let sh = GetSystemMetrics(SM_CYSCREEN).max(64);
                    let _ =
                        SetWindowLongPtrW(self.hwnd, GWL_STYLE, (WS_POPUP | WS_VISIBLE) as isize);
                    let _ =
                        SetWindowPos(self.hwnd, 0, 0, 0, sw, sh, SWP_NOZORDER | SWP_FRAMECHANGED);
                } else {
                    let _ = SetWindowLongPtrW(
                        self.hwnd,
                        GWL_STYLE,
                        (WS_OVERLAPPEDWINDOW | WS_VISIBLE) as isize,
                    );
                    let w = (self.windowed_rect.right - self.windowed_rect.left).max(320);
                    let h = (self.windowed_rect.bottom - self.windowed_rect.top).max(200);
                    let _ = SetWindowPos(
                        self.hwnd,
                        0,
                        self.windowed_rect.left,
                        self.windowed_rect.top,
                        w,
                        h,
                        SWP_NOZORDER | SWP_FRAMECHANGED,
                    );
                }
                let mut rc = Rect {
                    left: 0,
                    top: 0,
                    right: 0,
                    bottom: 0,
                };
                if GetClientRect(self.hwnd, addr_of_mut!(rc)) != 0 && !self.state_ptr.is_null() {
                    (*self.state_ptr).width = (rc.right - rc.left).max(64) as u32;
                    (*self.state_ptr).height = (rc.bottom - rc.top).max(64) as u32;
                }
            }
            focus_and_raise_window(self.hwnd);
        }

        pub(super) fn focus_window(&self) {
            if self.visible && self.hwnd != 0 {
                focus_and_raise_window(self.hwnd);
            }
        }

        pub(super) fn pump_keepalive(&mut self) {
            if self.hwnd == 0 {
                return;
            }
            // SAFETY: Drains pending Win32 messages into `WindowCallbackState::events` so Windows
            // keeps the window responsive during multi-second shader/level initialization without
            // discarding any keyboard or mouse events.
            let mut msg: Msg = unsafe { zeroed() };
            loop {
                // SAFETY: `msg` is a valid stack `Msg`.
                let has_msg = unsafe { PeekMessageW(addr_of_mut!(msg), 0, 0, 0, PM_REMOVE) };
                if has_msg == 0 {
                    break;
                }
                if msg.message == WM_QUIT {
                    self.request_close();
                } else {
                    // SAFETY: Translates and dispatches dequeued Win32 `MSG`.
                    unsafe {
                        let _ = TranslateMessage(addr_of!(msg));
                        let _ = DispatchMessageW(addr_of!(msg));
                    }
                }
            }
        }

        pub(super) fn set_title(&self, title: &str) {
            if self.hwnd != 0 {
                let wide = encode_wide_nul(title);
                // SAFETY: `wide` is NUL-terminated UTF-16 and `self.hwnd` is valid.
                unsafe {
                    let _ = SetWindowTextW(self.hwnd, wide.as_ptr());
                }
            }
        }

        pub(super) const fn hinstance(&self) -> usize {
            self.hinstance as usize
        }

        pub(super) const fn hwnd(&self) -> usize {
            self.hwnd as usize
        }

        pub(super) fn client_size(&self) -> (u32, u32) {
            // SAFETY: `self.state_ptr` is valid for the lifetime of `self`.
            let s = unsafe { &*self.state_ptr };
            (s.width, s.height)
        }

        pub(super) fn is_minimized(&self) -> bool {
            // SAFETY: `self.state_ptr` is valid for the lifetime of `self`.
            unsafe { (*self.state_ptr).minimized }
        }

        pub(super) fn dpi_scale_percent(&self) -> u16 {
            // SAFETY: `self.state_ptr` is valid for the lifetime of `self`.
            let s = unsafe { &*self.state_ptr };
            s.dpi_scale_percent
        }

        pub(super) fn request_close(&mut self) {
            // SAFETY: `self.state_ptr` is valid for the lifetime of `self`.
            let s = unsafe { &mut *self.state_ptr };
            s.close_requested = true;
        }

        pub(super) fn post_synthetic_key_down(&self, vk_code: u16) {
            // SAFETY: `self.hwnd` is valid; `PostMessageW` enqueues message thread-safely.
            unsafe {
                let _ = PostMessageW(self.hwnd, WM_KEYDOWN, usize::from(vk_code), 0);
            }
        }

        pub(super) fn post_synthetic_char(&self, ch: char) {
            // SAFETY: `self.hwnd` is valid.
            unsafe {
                let _ = PostMessageW(self.hwnd, WM_CHAR, ch as usize, 0);
            }
        }

        pub(super) fn post_synthetic_mouse_click(&self, x: i16, y: i16) {
            let packed = (((y as u16 as usize) << 16) | (x as u16 as usize)) as isize;
            // SAFETY: `self.hwnd` is valid; `PostMessageW` enqueues `WM_MOUSEMOVE` + `WM_LBUTTONDOWN`.
            unsafe {
                let _ = PostMessageW(self.hwnd, WM_MOUSEMOVE, 0, packed);
                let _ = PostMessageW(self.hwnd, WM_LBUTTONDOWN, 1, packed);
            }
        }

        pub(super) fn pump_messages(&mut self, out_input: &mut RawInputState) -> bool {
            out_input.begin_frame();
            // SAFETY: `Msg` is plain-old-data and safe to zero-initialize.
            let mut msg: Msg = unsafe { zeroed() };
            loop {
                // SAFETY: `msg` is a valid stack `Msg` struct.
                let has_msg = unsafe { PeekMessageW(addr_of_mut!(msg), 0, 0, 0, PM_REMOVE) };
                if has_msg == 0 {
                    break;
                }
                if msg.message == WM_QUIT {
                    self.request_close();
                } else {
                    // SAFETY: Translates and dispatches dequeued Win32 `MSG`.
                    unsafe {
                        let _ = TranslateMessage(addr_of!(msg));
                        let _ = DispatchMessageW(addr_of!(msg));
                    }
                }
            }

            // SAFETY: `DispatchMessageW` has returned; `self.state_ptr` is uniquely owned here.
            let state = unsafe { &mut *self.state_ptr };
            let (cw, ch) = (state.width, state.height);
            for ev in state.events.drain(..) {
                match ev {
                    QueuedEvent::KeyDown(k) => out_input.press_key(k),
                    QueuedEvent::KeyUp(k) => out_input.release_key(k),
                    QueuedEvent::Char(c) => out_input.push_text_input(c),
                    QueuedEvent::CursorPos(cx, cy) => out_input.set_cursor_position(cx, cy, cw, ch),
                    QueuedEvent::CursorLeft => out_input.set_cursor_outside(),
                    QueuedEvent::MouseDown(b) => out_input.press_mouse_button(b),
                    QueuedEvent::MouseUp(b) => out_input.release_mouse_button(b),
                    QueuedEvent::MouseDelta(dx, dy) => out_input.add_mouse_delta(dx, dy),
                    QueuedEvent::MouseWheel(w) => out_input.add_mouse_wheel(w),
                    QueuedEvent::ReleaseAll => out_input.release_all_held(),
                }
            }
            self.xinput.poll_first_connected(out_input);
            !state.close_requested
        }
    }

    impl Drop for PlatformWindowInner {
        fn drop(&mut self) {
            let cursor_locked = if self.state_ptr.is_null() {
                false
            } else {
                // SAFETY: `self.state_ptr` is still alive until freed below.
                unsafe {
                    let was = (*self.state_ptr).cursor_locked;
                    (*self.state_ptr).cursor_locked = false;
                    was
                }
            };
            if cursor_locked && self.visible {
                // SAFETY: Releases any active cursor clip/hide before destroying the window.
                unsafe {
                    let _ = ClipCursor(null());
                    let _ = ShowCursor(1);
                }
            }
            if self.hwnd != 0 {
                // SAFETY: Detaches `GWLP_USERDATA` before destroying `hwnd` so `WM_DESTROY` cannot
                // touch freed memory, then destroys the window and reclaims the `Box`.
                unsafe {
                    let _ = SetWindowLongPtrW(self.hwnd, GWLP_USERDATA, 0);
                    let _ = DestroyWindow(self.hwnd);
                }
                self.hwnd = 0;
            }
            if !self.state_ptr.is_null() {
                // SAFETY: `self.state_ptr` was created via `Box::into_raw` in `create`.
                unsafe {
                    drop(Box::from_raw(self.state_ptr));
                }
                self.state_ptr = null_mut();
            }
        }
    }
}

#[cfg(target_os = "linux")]
mod imp {
    use std::ffi::{c_char, c_int, c_uint, c_ulong, c_void, CString};
    use std::mem::{transmute_copy, zeroed};
    use std::ptr::{addr_of_mut, null, null_mut};

    use super::{KeyCode, MouseButton, RawInputState, WindowConfig};

    const RTLD_NOW: c_int = 2;
    const KEY_PRESS: c_int = 2;
    const KEY_RELEASE: c_int = 3;
    const BUTTON_PRESS: c_int = 4;
    const BUTTON_RELEASE: c_int = 5;
    const MOTION_NOTIFY: c_int = 6;
    const LEAVE_NOTIFY: c_int = 8;
    const FOCUS_OUT: c_int = 10;
    const CONFIGURE_NOTIFY: c_int = 22;
    const CLIENT_MESSAGE: c_int = 33;

    const EVENT_MASK: i64 =
        (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 6) | (1 << 5) | (1 << 17) | (1 << 21);

    #[link(name = "dl")]
    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
    }

    #[repr(C, align(8))]
    #[derive(Clone, Copy)]
    struct XEvent {
        words: [u64; 24],
    }

    struct X11Fns {
        open_display: unsafe extern "C" fn(*const c_char) -> *mut c_void,
        close_display: unsafe extern "C" fn(*mut c_void) -> c_int,
        default_screen: unsafe extern "C" fn(*mut c_void) -> c_int,
        root_window: unsafe extern "C" fn(*mut c_void, c_int) -> c_ulong,
        create_simple_window: unsafe extern "C" fn(
            *mut c_void,
            c_ulong,
            c_int,
            c_int,
            c_uint,
            c_uint,
            c_uint,
            c_ulong,
            c_ulong,
        ) -> c_ulong,
        select_input: unsafe extern "C" fn(*mut c_void, c_ulong, i64) -> c_int,
        store_name: unsafe extern "C" fn(*mut c_void, c_ulong, *const c_char) -> c_int,
        map_window: unsafe extern "C" fn(*mut c_void, c_ulong) -> c_int,
        destroy_window: unsafe extern "C" fn(*mut c_void, c_ulong) -> c_int,
        pending: unsafe extern "C" fn(*mut c_void) -> c_int,
        next_event: unsafe extern "C" fn(*mut c_void, *mut XEvent) -> c_int,
        lookup_keysym: unsafe extern "C" fn(*mut XEvent, c_int) -> c_ulong,
        intern_atom: unsafe extern "C" fn(*mut c_void, *const c_char, c_int) -> c_ulong,
        set_wm_protocols: unsafe extern "C" fn(*mut c_void, c_ulong, *mut c_ulong, c_int) -> c_int,
        flush: unsafe extern "C" fn(*mut c_void) -> c_int,
    }

    unsafe fn sym<F: Copy>(lib: *mut c_void, name: &std::ffi::CStr) -> Option<F> {
        // SAFETY: Queries symbol `name` on valid `dlopen` handle `lib` and reinterprets pointer-sized C fn.
        unsafe {
            let p = dlsym(lib, name.as_ptr());
            if p.is_null() {
                None
            } else {
                Some(transmute_copy::<*mut c_void, F>(&p))
            }
        }
    }

    fn map_keysym(ks: c_ulong) -> Option<KeyCode> {
        let low = (ks & 0xFFFF) as u32;
        match low {
            0x0061 | 0x0041 => Some(KeyCode::KeyA),
            0x0062 | 0x0042 => Some(KeyCode::KeyB),
            0x0063 | 0x0043 => Some(KeyCode::KeyC),
            0x0064 | 0x0044 => Some(KeyCode::KeyD),
            0x0065 | 0x0045 => Some(KeyCode::KeyE),
            0x0066 | 0x0046 => Some(KeyCode::KeyF),
            0x0067 | 0x0047 => Some(KeyCode::KeyG),
            0x0068 | 0x0048 => Some(KeyCode::KeyH),
            0x0069 | 0x0049 => Some(KeyCode::KeyI),
            0x006A | 0x004A => Some(KeyCode::KeyJ),
            0x006B | 0x004B => Some(KeyCode::KeyK),
            0x006C | 0x004C => Some(KeyCode::KeyL),
            0x006D | 0x004D => Some(KeyCode::KeyM),
            0x006E | 0x004E => Some(KeyCode::KeyN),
            0x006F | 0x004F => Some(KeyCode::KeyO),
            0x0070 | 0x0050 => Some(KeyCode::KeyP),
            0x0071 | 0x0051 => Some(KeyCode::KeyQ),
            0x0072 | 0x0052 => Some(KeyCode::KeyR),
            0x0073 | 0x0053 => Some(KeyCode::KeyS),
            0x0074 | 0x0054 => Some(KeyCode::KeyT),
            0x0075 | 0x0055 => Some(KeyCode::KeyU),
            0x0076 | 0x0056 => Some(KeyCode::KeyV),
            0x0077 | 0x0057 => Some(KeyCode::KeyW),
            0x0078 | 0x0058 => Some(KeyCode::KeyX),
            0x0079 | 0x0059 => Some(KeyCode::KeyY),
            0x007A | 0x005A => Some(KeyCode::KeyZ),
            0x0030 => Some(KeyCode::Digit0),
            0x0031 => Some(KeyCode::Digit1),
            0x0032 => Some(KeyCode::Digit2),
            0x0033 => Some(KeyCode::Digit3),
            0x0034 => Some(KeyCode::Digit4),
            0x0035 => Some(KeyCode::Digit5),
            0x0036 => Some(KeyCode::Digit6),
            0x0037 => Some(KeyCode::Digit7),
            0x0038 => Some(KeyCode::Digit8),
            0x0039 => Some(KeyCode::Digit9),
            0x0020 => Some(KeyCode::Space),
            0xFF08 => Some(KeyCode::Backspace),
            0xFF09 => Some(KeyCode::Tab),
            0xFF0D => Some(KeyCode::Enter),
            0xFF1B => Some(KeyCode::Escape),
            0xFF51 => Some(KeyCode::ArrowLeft),
            0xFF52 => Some(KeyCode::ArrowUp),
            0xFF53 => Some(KeyCode::ArrowRight),
            0xFF54 => Some(KeyCode::ArrowDown),
            0xFF50 => Some(KeyCode::Home),
            0xFF57 => Some(KeyCode::End),
            0xFF55 => Some(KeyCode::PageUp),
            0xFF56 => Some(KeyCode::PageDown),
            0xFF63 => Some(KeyCode::Insert),
            0xFFFF => Some(KeyCode::Delete),
            0xFFBE => Some(KeyCode::F1),
            0xFFBF => Some(KeyCode::F2),
            0xFFC0 => Some(KeyCode::F3),
            0xFFC1 => Some(KeyCode::F4),
            0xFFC2 => Some(KeyCode::F5),
            0xFFC3 => Some(KeyCode::F6),
            0xFFC4 => Some(KeyCode::F7),
            0xFFC5 => Some(KeyCode::F8),
            0xFFC6 => Some(KeyCode::F9),
            0xFFC7 => Some(KeyCode::F10),
            0xFFC8 => Some(KeyCode::F11),
            0xFFC9 => Some(KeyCode::F12),
            0xFFE1 => Some(KeyCode::ShiftLeft),
            0xFFE2 => Some(KeyCode::ShiftRight),
            0xFFE3 => Some(KeyCode::ControlLeft),
            0xFFE4 => Some(KeyCode::ControlRight),
            0xFFE9 => Some(KeyCode::AltLeft),
            0xFFEA => Some(KeyCode::AltRight),
            _ => None,
        }
    }

    pub(super) struct PlatformWindowInner {
        lib: *mut c_void,
        fns: Option<X11Fns>,
        display: *mut c_void,
        window: c_ulong,
        wm_delete_window: c_ulong,
        width: u32,
        height: u32,
        dpi_scale_percent: u16,
        close_requested: bool,
        cursor_locked: bool,
        cursor_visible: bool,
        borderless_fullscreen: bool,
        last_mouse_xy: Option<(i32, i32)>,
        synthetic_keys: Vec<u16>,
        synthetic_chars: Vec<char>,
        synthetic_clicks: Vec<(i16, i16)>,
    }

    impl PlatformWindowInner {
        #[allow(clippy::too_many_lines)]
        pub(super) fn create(config: &WindowConfig, visible: bool) -> Result<Self, String> {
            let width = config.width.max(64);
            let height = config.height.max(64);
            let mut lib = null_mut();
            let mut fns = None;
            let mut display = null_mut();
            let mut window: c_ulong = 1;
            let mut wm_delete_window: c_ulong = 0;

            if visible && std::env::var_os("DISPLAY").is_some() {
                // SAFETY: Dynamically loads `libX11.so.6` when an X11 display session is active.
                lib = unsafe { dlopen(c"libX11.so.6".as_ptr(), RTLD_NOW) };
                if !lib.is_null() {
                    // SAFETY: Resolves standard Xlib symbols from `libX11.so.6`.
                    let loaded = unsafe {
                        (|| -> Option<X11Fns> {
                            Some(X11Fns {
                                open_display: sym(lib, c"XOpenDisplay")?,
                                close_display: sym(lib, c"XCloseDisplay")?,
                                default_screen: sym(lib, c"XDefaultScreen")?,
                                root_window: sym(lib, c"XRootWindow")?,
                                create_simple_window: sym(lib, c"XCreateSimpleWindow")?,
                                select_input: sym(lib, c"XSelectInput")?,
                                store_name: sym(lib, c"XStoreName")?,
                                map_window: sym(lib, c"XMapWindow")?,
                                destroy_window: sym(lib, c"XDestroyWindow")?,
                                pending: sym(lib, c"XPending")?,
                                next_event: sym(lib, c"XNextEvent")?,
                                lookup_keysym: sym(lib, c"XLookupKeysym")?,
                                intern_atom: sym(lib, c"XInternAtom")?,
                                set_wm_protocols: sym(lib, c"XSetWMProtocols")?,
                                flush: sym(lib, c"XFlush")?,
                            })
                        })()
                    };
                    if let Some(x) = loaded {
                        // SAFETY: Connects to default `DISPLAY`, creates X11 top-level window, and maps it.
                        unsafe {
                            let dpy = (x.open_display)(null());
                            if !dpy.is_null() {
                                let scr = (x.default_screen)(dpy);
                                let root = (x.root_window)(dpy, scr);
                                let win = (x.create_simple_window)(
                                    dpy, root, 0, 0, width, height, 0, 0, 0,
                                );
                                if win != 0 {
                                    let _ = (x.select_input)(dpy, win, EVENT_MASK);
                                    if let Ok(title_c) = CString::new(config.title.as_str()) {
                                        let _ = (x.store_name)(dpy, win, title_c.as_ptr());
                                    }
                                    let mut del =
                                        (x.intern_atom)(dpy, c"WM_DELETE_WINDOW".as_ptr(), 0);
                                    if del != 0 {
                                        let _ =
                                            (x.set_wm_protocols)(dpy, win, addr_of_mut!(del), 1);
                                        wm_delete_window = del;
                                    }
                                    let _ = (x.map_window)(dpy, win);
                                    let _ = (x.flush)(dpy);
                                    display = dpy;
                                    window = win;
                                    fns = Some(x);
                                } else {
                                    let _ = (x.close_display)(dpy);
                                }
                            }
                        }
                    }
                    if fns.is_none() {
                        // SAFETY: Unloads `libX11.so.6` when falling back to headless mode.
                        unsafe {
                            let _ = dlclose(lib);
                        }
                        lib = null_mut();
                    }
                }
            }

            Ok(Self {
                lib,
                fns,
                display,
                window,
                wm_delete_window,
                width,
                height,
                dpi_scale_percent: config.dpi_scale_percent.max(100),
                close_requested: false,
                cursor_locked: false,
                cursor_visible: true,
                borderless_fullscreen: config.borderless_fullscreen,
                last_mouse_xy: None,
                synthetic_keys: Vec::new(),
                synthetic_chars: Vec::new(),
                synthetic_clicks: Vec::new(),
            })
        }

        pub(super) const fn is_cursor_locked(&self) -> bool {
            self.cursor_locked
        }

        pub(super) fn set_cursor_locked(&mut self, locked: bool) {
            self.cursor_locked = locked;
        }

        pub(super) const fn is_cursor_visible(&self) -> bool {
            self.cursor_visible
        }

        pub(super) fn set_cursor_visible(&mut self, visible: bool) {
            self.cursor_visible = visible;
        }

        pub(super) const fn is_borderless_fullscreen(&self) -> bool {
            self.borderless_fullscreen
        }

        pub(super) fn set_borderless_fullscreen(&mut self, fullscreen: bool) {
            self.borderless_fullscreen = fullscreen;
        }

        pub(super) fn set_title(&self, title: &str) {
            if let (Some(ref x), false) = (&self.fns, self.display.is_null()) {
                if let Ok(title_c) = CString::new(title) {
                    // SAFETY: Updates X11 window `WM_NAME` on valid `display` + `window`.
                    unsafe {
                        let _ = (x.store_name)(self.display, self.window, title_c.as_ptr());
                        let _ = (x.flush)(self.display);
                    }
                }
            }
        }

        pub(super) fn hinstance(&self) -> usize {
            self.display as usize
        }

        pub(super) const fn hwnd(&self) -> usize {
            self.window as usize
        }

        pub(super) const fn client_size(&self) -> (u32, u32) {
            (self.width, self.height)
        }

        pub(super) const fn is_minimized(&self) -> bool {
            false
        }

        pub(super) const fn dpi_scale_percent(&self) -> u16 {
            self.dpi_scale_percent
        }

        pub(super) fn request_close(&mut self) {
            self.close_requested = true;
        }

        pub(super) fn focus_window(&self) {}

        pub(super) fn pump_keepalive(&mut self) {}

        pub(super) fn post_synthetic_key_down(&mut self, vk_code: u16) {
            self.synthetic_keys.push(vk_code);
        }

        pub(super) fn post_synthetic_char(&mut self, ch: char) {
            self.synthetic_chars.push(ch);
        }

        pub(super) fn post_synthetic_mouse_click(&mut self, x: i16, y: i16) {
            self.synthetic_clicks.push((x, y));
        }

        #[allow(clippy::too_many_lines)]
        pub(super) fn pump_messages(&mut self, out_input: &mut RawInputState) -> bool {
            out_input.begin_frame();
            for vk in self.synthetic_keys.drain(..) {
                if vk == 0x57 {
                    out_input.press_key(KeyCode::KeyW);
                } else if vk == 0x20 {
                    out_input.press_key(KeyCode::Space);
                }
            }
            for ch in self.synthetic_chars.drain(..) {
                out_input.push_text_input(ch);
            }
            for (cx, cy) in self.synthetic_clicks.drain(..) {
                out_input.set_cursor_position(
                    f32::from(cx),
                    f32::from(cy),
                    self.width,
                    self.height,
                );
                out_input.press_mouse_button(MouseButton::Left);
            }

            if let (Some(ref x), false) = (&self.fns, self.display.is_null()) {
                // SAFETY: Drains pending X11 events from `self.display` into `out_input`.
                unsafe {
                    while (x.pending)(self.display) > 0 {
                        let mut ev: XEvent = zeroed();
                        let _ = (x.next_event)(self.display, addr_of_mut!(ev));
                        let bytes = ev.words.as_ptr().cast::<u8>();
                        let ev_type = std::ptr::read_unaligned(bytes.cast::<c_int>());
                        match ev_type {
                            KEY_PRESS => {
                                let ks = (x.lookup_keysym)(addr_of_mut!(ev), 0);
                                if let Some(kc) = map_keysym(ks) {
                                    out_input.press_key(kc);
                                }
                                if (0x20..=0x7E).contains(&ks) {
                                    if let Some(ch) = char::from_u32(ks as u32) {
                                        out_input.push_text_input(ch);
                                    }
                                }
                            }
                            KEY_RELEASE => {
                                let ks = (x.lookup_keysym)(addr_of_mut!(ev), 0);
                                if let Some(kc) = map_keysym(ks) {
                                    out_input.release_key(kc);
                                }
                            }
                            BUTTON_PRESS | BUTTON_RELEASE => {
                                let mx = std::ptr::read_unaligned(bytes.add(64).cast::<i32>());
                                let my = std::ptr::read_unaligned(bytes.add(68).cast::<i32>());
                                let btn = std::ptr::read_unaligned(bytes.add(84).cast::<u32>());
                                out_input.set_cursor_position(
                                    mx as f32,
                                    my as f32,
                                    self.width,
                                    self.height,
                                );
                                let pressed = ev_type == BUTTON_PRESS;
                                match btn {
                                    1 => {
                                        if pressed {
                                            out_input.press_mouse_button(MouseButton::Left);
                                        } else {
                                            out_input.release_mouse_button(MouseButton::Left);
                                        }
                                    }
                                    2 => {
                                        if pressed {
                                            out_input.press_mouse_button(MouseButton::Middle);
                                        } else {
                                            out_input.release_mouse_button(MouseButton::Middle);
                                        }
                                    }
                                    3 => {
                                        if pressed {
                                            out_input.press_mouse_button(MouseButton::Right);
                                        } else {
                                            out_input.release_mouse_button(MouseButton::Right);
                                        }
                                    }
                                    4 if pressed => out_input.add_mouse_wheel(1.0),
                                    5 if pressed => out_input.add_mouse_wheel(-1.0),
                                    _ => {}
                                }
                            }
                            MOTION_NOTIFY => {
                                let mx = std::ptr::read_unaligned(bytes.add(64).cast::<i32>());
                                let my = std::ptr::read_unaligned(bytes.add(68).cast::<i32>());
                                if let Some((px, py)) = self.last_mouse_xy {
                                    out_input.add_mouse_delta((mx - px) as f32, (my - py) as f32);
                                }
                                self.last_mouse_xy = Some((mx, my));
                                out_input.set_cursor_position(
                                    mx as f32,
                                    my as f32,
                                    self.width,
                                    self.height,
                                );
                            }
                            LEAVE_NOTIFY => {
                                self.last_mouse_xy = None;
                                out_input.set_cursor_outside();
                            }
                            FOCUS_OUT => {
                                self.last_mouse_xy = None;
                                out_input.release_all_held();
                            }
                            CONFIGURE_NOTIFY => {
                                let nw = std::ptr::read_unaligned(bytes.add(56).cast::<i32>());
                                let nh = std::ptr::read_unaligned(bytes.add(60).cast::<i32>());
                                if nw > 0 && nh > 0 {
                                    self.width = nw as u32;
                                    self.height = nh as u32;
                                }
                            }
                            CLIENT_MESSAGE => {
                                let l0 = std::ptr::read_unaligned(bytes.add(56).cast::<u64>());
                                if self.wm_delete_window != 0 && l0 == self.wm_delete_window {
                                    self.close_requested = true;
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            !self.close_requested
        }
    }

    impl Drop for PlatformWindowInner {
        fn drop(&mut self) {
            if let Some(ref x) = self.fns {
                if !self.display.is_null() {
                    // SAFETY: Destroys X11 window and closes display connection before `dlclose`.
                    unsafe {
                        if self.window > 1 {
                            let _ = (x.destroy_window)(self.display, self.window);
                        }
                        let _ = (x.close_display)(self.display);
                    }
                    self.display = null_mut();
                }
            }
            if !self.lib.is_null() {
                // SAFETY: Unloads `libX11.so.6` loaded via `dlopen`.
                unsafe {
                    let _ = dlclose(self.lib);
                }
                self.lib = null_mut();
            }
        }
    }
}

#[cfg(not(any(target_os = "windows", target_os = "linux")))]
mod imp {
    use super::{KeyCode, MouseButton, RawInputState, WindowConfig};

    pub(super) struct PlatformWindowInner {
        width: u32,
        height: u32,
        dpi_scale_percent: u16,
        close_requested: bool,
        cursor_locked: bool,
        cursor_visible: bool,
        borderless_fullscreen: bool,
        synthetic_keys: Vec<u16>,
        synthetic_chars: Vec<char>,
        synthetic_clicks: Vec<(i16, i16)>,
    }

    impl PlatformWindowInner {
        pub(super) fn create(config: &WindowConfig, _visible: bool) -> Result<Self, String> {
            Ok(Self {
                width: config.width.max(64),
                height: config.height.max(64),
                dpi_scale_percent: config.dpi_scale_percent.max(100),
                close_requested: false,
                cursor_locked: false,
                cursor_visible: true,
                borderless_fullscreen: config.borderless_fullscreen,
                synthetic_keys: Vec::new(),
                synthetic_chars: Vec::new(),
                synthetic_clicks: Vec::new(),
            })
        }

        pub(super) const fn is_cursor_locked(&self) -> bool {
            self.cursor_locked
        }

        pub(super) fn set_cursor_locked(&mut self, locked: bool) {
            self.cursor_locked = locked;
        }

        pub(super) const fn is_cursor_visible(&self) -> bool {
            self.cursor_visible
        }

        pub(super) fn set_cursor_visible(&mut self, visible: bool) {
            self.cursor_visible = visible;
        }

        pub(super) const fn is_borderless_fullscreen(&self) -> bool {
            self.borderless_fullscreen
        }

        pub(super) fn set_borderless_fullscreen(&mut self, fullscreen: bool) {
            self.borderless_fullscreen = fullscreen;
        }

        pub(super) fn set_title(&self, _title: &str) {}

        pub(super) const fn hinstance(&self) -> usize {
            0
        }

        pub(super) const fn hwnd(&self) -> usize {
            1
        }

        pub(super) const fn client_size(&self) -> (u32, u32) {
            (self.width, self.height)
        }

        pub(super) const fn is_minimized(&self) -> bool {
            false
        }

        pub(super) const fn dpi_scale_percent(&self) -> u16 {
            self.dpi_scale_percent
        }

        pub(super) fn request_close(&mut self) {
            self.close_requested = true;
        }

        pub(super) fn focus_window(&self) {}

        pub(super) fn pump_keepalive(&mut self) {}

        pub(super) fn post_synthetic_key_down(&mut self, vk_code: u16) {
            self.synthetic_keys.push(vk_code);
        }

        pub(super) fn post_synthetic_char(&mut self, ch: char) {
            self.synthetic_chars.push(ch);
        }

        pub(super) fn post_synthetic_mouse_click(&mut self, x: i16, y: i16) {
            self.synthetic_clicks.push((x, y));
        }

        pub(super) fn pump_messages(&mut self, out_input: &mut RawInputState) -> bool {
            out_input.begin_frame();
            for vk in self.synthetic_keys.drain(..) {
                if vk == 0x57 {
                    out_input.press_key(KeyCode::KeyW);
                } else if vk == 0x20 {
                    out_input.press_key(KeyCode::Space);
                }
            }
            for ch in self.synthetic_chars.drain(..) {
                out_input.push_text_input(ch);
            }
            for (cx, cy) in self.synthetic_clicks.drain(..) {
                out_input.set_cursor_position(
                    f32::from(cx),
                    f32::from(cy),
                    self.width,
                    self.height,
                );
                out_input.press_mouse_button(MouseButton::Left);
            }
            !self.close_requested
        }
    }
}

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
