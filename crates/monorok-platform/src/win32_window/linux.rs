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
                            let win =
                                (x.create_simple_window)(dpy, root, 0, 0, width, height, 0, 0, 0);
                            if win != 0 {
                                let _ = (x.select_input)(dpy, win, EVENT_MASK);
                                if let Ok(title_c) = CString::new(config.title.as_str()) {
                                    let _ = (x.store_name)(dpy, win, title_c.as_ptr());
                                }
                                let mut del = (x.intern_atom)(dpy, c"WM_DELETE_WINDOW".as_ptr(), 0);
                                if del != 0 {
                                    let _ = (x.set_wm_protocols)(dpy, win, addr_of_mut!(del), 1);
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
            out_input.set_cursor_position(f32::from(cx), f32::from(cy), self.width, self.height);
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
