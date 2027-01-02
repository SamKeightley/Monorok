use std::mem::size_of;
use std::ptr::{addr_of, addr_of_mut, null};

use super::ffi::{
    ClipCursor, DefWindowProcW, Dword, FillRect, GetClientRect, GetWindowLongPtrW, Hbrush, Hwnd,
    Lparam, Lresult, Rect, SetCursor, SetWindowPos, ShowCursor, TrackMouseEvent,
    TrackMouseEventDesc, Uint, Wparam, GWLP_USERDATA, HTCLIENT, SIZE_MINIMIZED, SWP_NOACTIVATE,
    SWP_NOZORDER, TME_LEAVE, WM_CHAR, WM_CLOSE, WM_DESTROY, WM_DPICHANGED, WM_ERASEBKGND, WM_INPUT,
    WM_KEYDOWN, WM_KEYUP, WM_KILLFOCUS, WM_LBUTTONDOWN, WM_LBUTTONUP, WM_MBUTTONDOWN, WM_MBUTTONUP,
    WM_MOUSELEAVE, WM_MOUSEMOVE, WM_MOUSEWHEEL, WM_RBUTTONDOWN, WM_RBUTTONUP, WM_SETCURSOR,
    WM_SIZE, WM_SYSKEYDOWN, WM_SYSKEYUP, WM_XBUTTONDOWN, WM_XBUTTONUP,
};
use super::input::{decode_mouse_lparam, map_vk_to_keycode, read_raw_mouse_delta, QueuedEvent};
use super::MouseButton;

#[allow(clippy::struct_excessive_bools)]
pub(super) struct WindowCallbackState {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) minimized: bool,
    pub(super) dpi_scale_percent: u16,
    pub(super) close_requested: bool,
    pub(super) visible: bool,
    pub(super) cursor_locked: bool,
    pub(super) cursor_visible: bool,
    pub(super) tracking_mouse_leave: bool,
    pub(super) dark_brush: Hbrush,
    pub(super) events: Vec<QueuedEvent>,
}

#[allow(clippy::too_many_lines)]
pub(super) unsafe extern "system" fn monorok_wnd_proc(
    hwnd: Hwnd,
    msg: Uint,
    w_param: Wparam,
    l_param: Lparam,
) -> Lresult {
    // SAFETY: `hwnd` is a valid window handle passed by Windows `DispatchMessageW`.
    let user_ptr = unsafe { GetWindowLongPtrW(hwnd, GWLP_USERDATA) } as *mut WindowCallbackState;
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
