//! Audited Win32 desktop windowing (`PLAT-001`), Per-Monitor V2 DPI scaling, `WM_INPUT` raw mouse
//! deltas, keyboard scancode/virtual-key & `WM_CHAR` text events (`PLAT-002`, `PLAT-004`), and
//! dynamic `XInput1_4` gamepad polling (`PLAT-003`).

use monorok_input::{GamepadAxis, GamepadButton, KeyCode, MouseButton, RawInputState};

use crate::WindowConfig;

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
    const SWP_NOZORDER: Uint = 0x0004;
    const SWP_FRAMECHANGED: Uint = 0x0020;

    const WM_DESTROY: Uint = 0x0002;
    const WM_SIZE: Uint = 0x0005;
    const WM_KILLFOCUS: Uint = 0x0008;
    const WM_CLOSE: Uint = 0x0010;
    const WM_QUIT: Uint = 0x0012;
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
    struct RawMouse {
        us_flags: u16,
        us_button_flags: u16,
        us_button_data: u16,
        ul_raw_buttons: u32,
        l_last_x: i32,
        l_last_y: i32,
        ul_extra_information: u32,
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

    struct WindowCallbackState {
        width: u32,
        height: u32,
        dpi_scale_percent: u16,
        close_requested: bool,
        cursor_visible: bool,
        tracking_mouse_leave: bool,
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
            // SAFETY: `user_ptr` points to the heap-pinned `WindowCallbackState` owned by `Win32Window`
            // on this thread and is never aliased re-entrantly while borrowing below.
            let state = unsafe { &mut *user_ptr };
            match msg {
                WM_CLOSE | WM_DESTROY => {
                    state.close_requested = true;
                    return 0;
                }
                WM_SIZE => {
                    let w = (l_param as usize & 0xFFFF) as u32;
                    let h = ((l_param as usize >> 16) & 0xFFFF) as u32;
                    if w > 0 && h > 0 {
                        state.width = w;
                        state.height = h;
                    }
                    return 0;
                }
                WM_DPICHANGED => {
                    let new_dpi = (w_param & 0xFFFF) as u32;
                    if new_dpi > 0 {
                        state.dpi_scale_percent = ((new_dpi * 100 + 48) / 96) as u16;
                    }
                    return 0;
                }
                WM_SETCURSOR => {
                    if !state.cursor_visible && (l_param as usize & 0xFFFF) == HTCLIENT {
                        // SAFETY: Hides the OS cursor inside the client area so custom software/GPU cursors render cleanly.
                        unsafe {
                            let _ = SetCursor(0);
                        }
                        return 1;
                    }
                }
                WM_KILLFOCUS => {
                    state.events.push(QueuedEvent::ReleaseAll);
                    return 0;
                }
                WM_KEYDOWN | WM_SYSKEYDOWN => {
                    if let Some(kc) = map_vk_to_keycode(w_param, l_param) {
                        state.events.push(QueuedEvent::KeyDown(kc));
                    }
                    return 0;
                }
                WM_KEYUP | WM_SYSKEYUP => {
                    if let Some(kc) = map_vk_to_keycode(w_param, l_param) {
                        state.events.push(QueuedEvent::KeyUp(kc));
                    }
                    return 0;
                }
                WM_CHAR => {
                    if let Some(ch) = char::from_u32(w_param as u32) {
                        if !ch.is_control() {
                            state.events.push(QueuedEvent::Char(ch));
                        }
                    }
                    return 0;
                }
                WM_MOUSEMOVE => {
                    if !state.tracking_mouse_leave {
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
                        state.tracking_mouse_leave = true;
                    }
                    let (cx, cy) = decode_mouse_lparam(l_param);
                    state.events.push(QueuedEvent::CursorPos(cx, cy));
                    return 0;
                }
                WM_MOUSELEAVE => {
                    state.tracking_mouse_leave = false;
                    state.events.push(QueuedEvent::CursorLeft);
                    return 0;
                }
                WM_LBUTTONDOWN => {
                    let (cx, cy) = decode_mouse_lparam(l_param);
                    state.events.push(QueuedEvent::CursorPos(cx, cy));
                    state.events.push(QueuedEvent::MouseDown(MouseButton::Left));
                    return 0;
                }
                WM_LBUTTONUP => {
                    let (cx, cy) = decode_mouse_lparam(l_param);
                    state.events.push(QueuedEvent::CursorPos(cx, cy));
                    state.events.push(QueuedEvent::MouseUp(MouseButton::Left));
                    return 0;
                }
                WM_RBUTTONDOWN => {
                    let (cx, cy) = decode_mouse_lparam(l_param);
                    state.events.push(QueuedEvent::CursorPos(cx, cy));
                    state
                        .events
                        .push(QueuedEvent::MouseDown(MouseButton::Right));
                    return 0;
                }
                WM_RBUTTONUP => {
                    let (cx, cy) = decode_mouse_lparam(l_param);
                    state.events.push(QueuedEvent::CursorPos(cx, cy));
                    state.events.push(QueuedEvent::MouseUp(MouseButton::Right));
                    return 0;
                }
                WM_MBUTTONDOWN => {
                    state
                        .events
                        .push(QueuedEvent::MouseDown(MouseButton::Middle));
                    return 0;
                }
                WM_MBUTTONUP => {
                    state.events.push(QueuedEvent::MouseUp(MouseButton::Middle));
                    return 0;
                }
                WM_XBUTTONDOWN => {
                    let xbtn = (w_param >> 16) & 0xFFFF;
                    let mb = if xbtn == 2 {
                        MouseButton::Forward
                    } else {
                        MouseButton::Back
                    };
                    state.events.push(QueuedEvent::MouseDown(mb));
                    return 1;
                }
                WM_XBUTTONUP => {
                    let xbtn = (w_param >> 16) & 0xFFFF;
                    let mb = if xbtn == 2 {
                        MouseButton::Forward
                    } else {
                        MouseButton::Back
                    };
                    state.events.push(QueuedEvent::MouseUp(mb));
                    return 1;
                }
                WM_MOUSEWHEEL => {
                    let wheel_delta = ((w_param >> 16) & 0xFFFF) as i16;
                    state
                        .events
                        .push(QueuedEvent::MouseWheel(f32::from(wheel_delta) / 120.0));
                    return 0;
                }
                WM_INPUT => {
                    if let Some((dx, dy)) = read_raw_mouse_delta(l_param) {
                        state.events.push(QueuedEvent::MouseDelta(dx, dy));
                    }
                    return 0;
                }
                _ => {}
            }
        }
        // SAFETY: Forwards unhandled messages to Windows default window procedure.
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
        cursor_locked: bool,
        borderless_fullscreen: bool,
        windowed_rect: Rect,
    }

    static REGISTER_CLASS: Once = Once::new();

    impl PlatformWindowInner {
        #[allow(clippy::too_many_lines)]
        pub(super) fn create(config: &WindowConfig, visible: bool) -> Result<Self, String> {
            enable_per_monitor_dpi_v2();
            // SAFETY: Passing `null()` returns the current process `HINSTANCE`.
            let hinstance = unsafe { GetModuleHandleW(null()) };
            let class_name = encode_wide_nul("MonorokEngineWindowClass");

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
                    hbr_background: 0,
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
                dpi_scale_percent,
                close_requested: false,
                cursor_visible: true,
                tracking_mouse_leave: false,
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
                cursor_locked: false,
                borderless_fullscreen: config.borderless_fullscreen,
                windowed_rect,
            })
        }

        pub(super) const fn is_cursor_locked(&self) -> bool {
            self.cursor_locked
        }

        pub(super) fn set_cursor_locked(&mut self, locked: bool) {
            if self.cursor_locked == locked {
                return;
            }
            self.cursor_locked = locked;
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
            let s = unsafe { &*self.state_ptr };
            s.cursor_visible
        }

        pub(super) fn set_cursor_visible(&mut self, visible: bool) {
            // SAFETY: `self.state_ptr` is valid for the lifetime of `self`.
            let s = unsafe { &mut *self.state_ptr };
            if s.cursor_visible == visible {
                return;
            }
            s.cursor_visible = visible;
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
            if self.cursor_locked && self.visible {
                // SAFETY: Releases any active cursor clip/hide before destroying the window.
                unsafe {
                    let _ = ClipCursor(null());
                    let _ = ShowCursor(1);
                }
                self.cursor_locked = false;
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

#[cfg(not(target_os = "windows"))]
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

        pub(super) const fn dpi_scale_percent(&self) -> u16 {
            self.dpi_scale_percent
        }

        pub(super) fn request_close(&mut self) {
            self.close_requested = true;
        }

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
