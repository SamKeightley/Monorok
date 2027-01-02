use std::mem::{size_of, zeroed};
use std::ptr::{addr_of, addr_of_mut, null, null_mut};
use std::sync::Once;

#[cfg(test)]
pub(super) use super::ffi::RawMouse;
use super::ffi::{
    AdjustWindowRectEx, ClientToScreen, ClipCursor, CreateSolidBrush, CreateWindowExW,
    DestroyWindow, DispatchMessageW, GetClientRect, GetModuleHandleW, GetSystemMetrics,
    GetWindowRect, Hbrush, Hinstance, Hwnd, LoadCursorW, Msg, PeekMessageW, Point, PostMessageW,
    RawInputDevice, Rect, RegisterClassExW, RegisterRawInputDevices, SetCursor, SetWindowLongPtrW,
    SetWindowPos, SetWindowTextW, ShowCursor, ShowWindow, TranslateMessage, Uint, WndClassExW,
    CS_HREDRAW, CS_VREDRAW, CW_USEDEFAULT, GWLP_USERDATA, GWL_STYLE, IDC_ARROW, PM_REMOVE,
    SM_CXSCREEN, SM_CYSCREEN, SWP_FRAMECHANGED, SWP_NOZORDER, SW_SHOW, WM_CHAR, WM_KEYDOWN,
    WM_LBUTTONDOWN, WM_MOUSEMOVE, WM_QUIT, WS_OVERLAPPEDWINDOW, WS_POPUP, WS_VISIBLE,
};
use super::input::{
    disable_windows_ghosting, enable_per_monitor_dpi_v2, encode_wide_nul, focus_and_raise_window,
    query_window_dpi_percent, QueuedEvent, XInputLoader,
};
use super::wndproc::{monorok_wnd_proc, WindowCallbackState};
use super::{RawInputState, WindowConfig};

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
        let dark_brush = *DARK_BG_BRUSH.get_or_init(|| unsafe { CreateSolidBrush(0x0012_100E) });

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
                    let _ = SetWindowPos(hwnd, 0, 0, 0, sw, sh, SWP_NOZORDER | SWP_FRAMECHANGED);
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
                let _ = SetWindowLongPtrW(self.hwnd, GWL_STYLE, (WS_POPUP | WS_VISIBLE) as isize);
                let _ = SetWindowPos(self.hwnd, 0, 0, 0, sw, sh, SWP_NOZORDER | SWP_FRAMECHANGED);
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
