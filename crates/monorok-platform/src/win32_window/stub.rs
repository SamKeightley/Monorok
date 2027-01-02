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
            out_input.set_cursor_position(f32::from(cx), f32::from(cy), self.width, self.height);
            out_input.press_mouse_button(MouseButton::Left);
        }
        !self.close_requested
    }
}
