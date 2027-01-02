use std::ffi::c_void;

pub(super) type Hwnd = isize;
pub(super) type Hinstance = isize;
pub(super) type Hmodule = isize;
pub(super) type Hicon = isize;
pub(super) type Hcursor = isize;
pub(super) type Hbrush = isize;
pub(super) type Lresult = isize;
pub(super) type Wparam = usize;
pub(super) type Lparam = isize;
pub(super) type Uint = u32;
pub(super) type Dword = u32;
pub(super) type Atom = u16;
pub(super) type Bool = i32;

pub(super) const CS_HREDRAW: Uint = 0x0002;
pub(super) const CS_VREDRAW: Uint = 0x0001;
pub(super) const WS_OVERLAPPEDWINDOW: Dword = 0x00CF_0000;
pub(super) const WS_POPUP: Dword = 0x8000_0000;
pub(super) const WS_VISIBLE: Dword = 0x1000_0000;
pub(super) const CW_USEDEFAULT: i32 = -2_147_483_648;
pub(super) const SW_SHOW: i32 = 5;
pub(super) const PM_REMOVE: Uint = 0x0001;
pub(super) const GWL_STYLE: i32 = -16;
pub(super) const GWLP_USERDATA: i32 = -21;
pub(super) const IDC_ARROW: *const u16 = 32_512 as *const u16;
pub(super) const HTCLIENT: usize = 1;
pub(super) const TME_LEAVE: Dword = 0x0000_0002;
pub(super) const SM_CXSCREEN: i32 = 0;
pub(super) const SM_CYSCREEN: i32 = 1;
pub(super) const HWND_TOPMOST: Hwnd = -1;
pub(super) const HWND_NOTOPMOST: Hwnd = -2;
pub(super) const SWP_NOSIZE: Uint = 0x0001;
pub(super) const SWP_NOMOVE: Uint = 0x0002;
pub(super) const SWP_NOZORDER: Uint = 0x0004;
pub(super) const SWP_NOACTIVATE: Uint = 0x0010;
pub(super) const SWP_FRAMECHANGED: Uint = 0x0020;
pub(super) const SWP_SHOWWINDOW: Uint = 0x0040;
pub(super) const SIZE_MINIMIZED: Wparam = 1;

pub(super) const WM_DESTROY: Uint = 0x0002;
pub(super) const WM_SIZE: Uint = 0x0005;
pub(super) const WM_KILLFOCUS: Uint = 0x0008;
pub(super) const WM_CLOSE: Uint = 0x0010;
pub(super) const WM_QUIT: Uint = 0x0012;
pub(super) const WM_ERASEBKGND: Uint = 0x0014;
pub(super) const WM_SETCURSOR: Uint = 0x0020;
pub(super) const WM_INPUT: Uint = 0x00FF;
pub(super) const WM_KEYDOWN: Uint = 0x0100;
pub(super) const WM_KEYUP: Uint = 0x0101;
pub(super) const WM_CHAR: Uint = 0x0102;
pub(super) const WM_SYSKEYDOWN: Uint = 0x0104;
pub(super) const WM_SYSKEYUP: Uint = 0x0105;
pub(super) const WM_MOUSEMOVE: Uint = 0x0200;
pub(super) const WM_LBUTTONDOWN: Uint = 0x0201;
pub(super) const WM_LBUTTONUP: Uint = 0x0202;
pub(super) const WM_RBUTTONDOWN: Uint = 0x0204;
pub(super) const WM_RBUTTONUP: Uint = 0x0205;
pub(super) const WM_MBUTTONDOWN: Uint = 0x0207;
pub(super) const WM_MBUTTONUP: Uint = 0x0208;
pub(super) const WM_MOUSEWHEEL: Uint = 0x020A;
pub(super) const WM_XBUTTONDOWN: Uint = 0x020B;
pub(super) const WM_XBUTTONUP: Uint = 0x020C;
pub(super) const WM_MOUSELEAVE: Uint = 0x02A3;
pub(super) const WM_DPICHANGED: Uint = 0x02E0;

pub(super) const RID_INPUT: Uint = 0x1000_0003;
pub(super) const RIM_TYPEMOUSE: Dword = 0;
pub(super) const MOUSE_MOVE_ABSOLUTE: u16 = 0x0001;

pub(super) const XINPUT_GAMEPAD_A: u16 = 0x1000;
pub(super) const XINPUT_GAMEPAD_B: u16 = 0x2000;
pub(super) const XINPUT_GAMEPAD_X: u16 = 0x4000;
pub(super) const XINPUT_GAMEPAD_Y: u16 = 0x8000;
pub(super) const XINPUT_GAMEPAD_LEFT_SHOULDER: u16 = 0x0100;
pub(super) const XINPUT_GAMEPAD_RIGHT_SHOULDER: u16 = 0x0200;

pub(super) type WndProcFn = unsafe extern "system" fn(Hwnd, Uint, Wparam, Lparam) -> Lresult;
pub(super) type SetProcessDpiAwarenessContextFn = unsafe extern "system" fn(isize) -> Bool;
pub(super) type DisableProcessWindowsGhostingFn = unsafe extern "system" fn();
pub(super) type GetDpiForWindowFn = unsafe extern "system" fn(Hwnd) -> Uint;
pub(super) type XInputGetStateFn = unsafe extern "system" fn(Dword, *mut XInputState) -> Dword;

#[repr(C)]
pub(super) struct WndClassExW {
    pub(super) cb_size: Uint,
    pub(super) style: Uint,
    pub(super) lpfn_wnd_proc: Option<WndProcFn>,
    pub(super) cb_cls_extra: i32,
    pub(super) cb_wnd_extra: i32,
    pub(super) h_instance: Hinstance,
    pub(super) h_icon: Hicon,
    pub(super) h_cursor: Hcursor,
    pub(super) hbr_background: Hbrush,
    pub(super) lpsz_menu_name: *const u16,
    pub(super) lpsz_class_name: *const u16,
    pub(super) h_icon_sm: Hicon,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Point {
    pub(super) x: i32,
    pub(super) y: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Rect {
    pub(super) left: i32,
    pub(super) top: i32,
    pub(super) right: i32,
    pub(super) bottom: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Msg {
    pub(super) hwnd: Hwnd,
    pub(super) message: Uint,
    pub(super) w_param: Wparam,
    pub(super) l_param: Lparam,
    pub(super) time: Dword,
    pub(super) pt: Point,
    pub(super) l_private: Dword,
}

#[repr(C)]
pub(super) struct TrackMouseEventDesc {
    pub(super) cb_size: Dword,
    pub(super) dw_flags: Dword,
    pub(super) hwnd_track: Hwnd,
    pub(super) dw_hover_time: Dword,
}

#[repr(C)]
pub(super) struct RawInputDevice {
    pub(super) usage_page: u16,
    pub(super) usage: u16,
    pub(super) flags: Dword,
    pub(super) hwnd_target: Hwnd,
}

#[repr(C)]
pub(super) struct RawInputHeader {
    pub(super) dw_type: Dword,
    pub(super) dw_size: Dword,
    pub(super) h_device: isize,
    pub(super) w_param: Wparam,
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
pub(super) struct RawInputMousePacket {
    pub(super) header: RawInputHeader,
    pub(super) mouse: RawMouse,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct XInputGamepad {
    pub(super) w_buttons: u16,
    pub(super) b_left_trigger: u8,
    pub(super) b_right_trigger: u8,
    pub(super) s_thumb_lx: i16,
    pub(super) s_thumb_ly: i16,
    pub(super) s_thumb_rx: i16,
    pub(super) s_thumb_ry: i16,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct XInputState {
    pub(super) dw_packet_number: Dword,
    pub(super) gamepad: XInputGamepad,
}

#[link(name = "kernel32")]
unsafe extern "system" {
    pub(super) fn GetModuleHandleW(lp_module_name: *const u16) -> Hmodule;
    pub(super) fn LoadLibraryW(lp_lib_file_name: *const u16) -> Hmodule;
    pub(super) fn FreeLibrary(h_lib_module: Hmodule) -> Bool;
    pub(super) fn GetProcAddress(
        h_module: Hmodule,
        lp_proc_name: *const std::ffi::c_char,
    ) -> *mut c_void;
    pub(super) fn GetCurrentThreadId() -> Dword;
}

#[link(name = "gdi32")]
unsafe extern "system" {
    pub(super) fn CreateSolidBrush(color: Dword) -> Hbrush;
}

#[link(name = "user32")]
unsafe extern "system" {
    pub(super) fn RegisterClassExW(lpwcx: *const WndClassExW) -> Atom;
    pub(super) fn CreateWindowExW(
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
    pub(super) fn DestroyWindow(h_wnd: Hwnd) -> Bool;
    pub(super) fn ShowWindow(h_wnd: Hwnd, n_cmd_show: i32) -> Bool;
    pub(super) fn SetForegroundWindow(h_wnd: Hwnd) -> Bool;
    pub(super) fn GetForegroundWindow() -> Hwnd;
    pub(super) fn GetWindowThreadProcessId(h_wnd: Hwnd, lpdw_process_id: *mut Dword) -> Dword;
    pub(super) fn AttachThreadInput(id_attach: Dword, id_attach_to: Dword, f_attach: Bool) -> Bool;
    pub(super) fn BringWindowToTop(h_wnd: Hwnd) -> Bool;
    pub(super) fn SetActiveWindow(h_wnd: Hwnd) -> Hwnd;
    pub(super) fn SetFocus(h_wnd: Hwnd) -> Hwnd;
    pub(super) fn FillRect(h_dc: isize, lprc: *const Rect, hbr: Hbrush) -> i32;
    pub(super) fn DefWindowProcW(
        h_wnd: Hwnd,
        msg: Uint,
        w_param: Wparam,
        l_param: Lparam,
    ) -> Lresult;
    pub(super) fn PeekMessageW(
        lp_msg: *mut Msg,
        h_wnd: Hwnd,
        w_msg_filter_min: Uint,
        w_msg_filter_max: Uint,
        w_remove_msg: Uint,
    ) -> Bool;
    pub(super) fn TranslateMessage(lp_msg: *const Msg) -> Bool;
    pub(super) fn DispatchMessageW(lp_msg: *const Msg) -> Lresult;
    pub(super) fn PostMessageW(h_wnd: Hwnd, msg: Uint, w_param: Wparam, l_param: Lparam) -> Bool;
    pub(super) fn SetWindowLongPtrW(h_wnd: Hwnd, n_index: i32, dw_new_long: isize) -> isize;
    pub(super) fn GetWindowLongPtrW(h_wnd: Hwnd, n_index: i32) -> isize;
    pub(super) fn AdjustWindowRectEx(
        lp_rect: *mut Rect,
        dw_style: Dword,
        b_menu: Bool,
        dw_ex_style: Dword,
    ) -> Bool;
    pub(super) fn LoadCursorW(h_instance: Hinstance, lp_cursor_name: *const u16) -> Hcursor;
    pub(super) fn RegisterRawInputDevices(
        p_raw_input_devices: *const RawInputDevice,
        ui_num_devices: Uint,
        cb_size: Uint,
    ) -> Bool;
    pub(super) fn GetRawInputData(
        h_raw_input: isize,
        ui_command: Uint,
        p_data: *mut c_void,
        pcb_size: *mut Uint,
        cb_size_header: Uint,
    ) -> Uint;
    pub(super) fn SetWindowTextW(h_wnd: Hwnd, lp_string: *const u16) -> Bool;
    pub(super) fn GetClientRect(h_wnd: Hwnd, lp_rect: *mut Rect) -> Bool;
    pub(super) fn ClientToScreen(h_wnd: Hwnd, lp_point: *mut Point) -> Bool;
    pub(super) fn ClipCursor(lp_rect: *const Rect) -> Bool;
    pub(super) fn ShowCursor(b_show: Bool) -> i32;
    pub(super) fn SetCursor(h_cursor: Hcursor) -> Hcursor;
    pub(super) fn TrackMouseEvent(lp_event_track: *mut TrackMouseEventDesc) -> Bool;
    pub(super) fn GetSystemMetrics(n_index: i32) -> i32;
    pub(super) fn GetWindowRect(h_wnd: Hwnd, lp_rect: *mut Rect) -> Bool;
    pub(super) fn SetWindowPos(
        h_wnd: Hwnd,
        h_wnd_insert_after: Hwnd,
        x: i32,
        y: i32,
        cx: i32,
        cy: i32,
        u_flags: Uint,
    ) -> Bool;
}
