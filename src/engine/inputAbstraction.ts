export type InputDeviceKind = 'keyboard' | 'mouse' | 'gamepad';
export type PlatformInputBackend = 'win32' | 'linux' | 'macos';

export interface InputBinding {
  id: string;
  device: InputDeviceKind;
  code: string;
  label: string;
  scale?: number; // +1 or -1 for axis bindings
}

export interface GameActionConfig {
  id: string;
  name: string;
  kind: 'digital' | 'axis';
  deadzone: number;
  bindings: InputBinding[];
}

export interface RawInputState {
  pressedKeys: string[];
  pressedMouseButtons: string[];
  mouseDeltaX: number;
  mouseDeltaY: number;
  gamepadAxes: {
    leftX: number;
    leftY: number;
    rightX: number;
    rightY: number;
    l2: number;
    r2: number;
  };
  gamepadButtons: string[];
}

export interface EvaluatedActionState {
  actionId: string;
  name: string;
  kind: 'digital' | 'axis';
  value: number; // Quantized to 1/1000 for deterministic replay
  active: boolean;
  triggeredBy: string | null;
}

export interface PlatformInputAdapterInfo {
  id: PlatformInputBackend;
  label: string;
  osApis: string;
  latencyProfile: string;
  normalizationNote: string;
}

export const PLATFORM_INPUT_ADAPTERS: Record<PlatformInputBackend, PlatformInputAdapterInfo> = {
  win32: {
    id: 'win32',
    label: 'Windows Desktop',
    osApis: 'Win32 RawInput + Windows.Gaming.Input',
    latencyProfile: 'Sub-millisecond WM_INPUT polling (1000 Hz mouse)',
    normalizationNote:
      'Translates Win32 virtual scan codes and RawInput HID reports into canonical Monorok KeyCode & quantized i16 axes.',
  },
  linux: {
    id: 'linux',
    label: 'Linux Desktop',
    osApis: 'Wayland wl_seat + evdev / hidraw',
    latencyProfile: 'Direct kernel evdev event ring with zero X11 lag',
    normalizationNote:
      'Maps Linux evdev scan codes and udev gamepad descriptors into the exact same deterministic InputFrame struct.',
  },
  macos: {
    id: 'macos',
    label: 'macOS Apple Silicon',
    osApis: 'AppKit NSEvent + GameController.framework',
    latencyProfile: 'Native HID coalesced mouse deltas & GCController profiles',
    normalizationNote:
      'Normalizes Carbon/AppKit key codes and Apple GCExtendedGamepad thumbsticks into identical deadzone-filtered axes.',
  },
};

export const INITIAL_RAW_INPUT_STATE: RawInputState = {
  pressedKeys: [],
  pressedMouseButtons: [],
  mouseDeltaX: 0,
  mouseDeltaY: 0,
  gamepadAxes: {
    leftX: 0,
    leftY: 0,
    rightX: 0,
    rightY: 0,
    l2: 0,
    r2: 0,
  },
  gamepadButtons: [],
};

export const DEFAULT_GAME_ACTIONS: GameActionConfig[] = [
  {
    id: 'move_forward',
    name: 'Move Forward / Back',
    kind: 'axis',
    deadzone: 0.12,
    bindings: [
      { id: 'b-w', device: 'keyboard', code: 'KeyW', label: 'W (+1)', scale: 1 },
      { id: 'b-s', device: 'keyboard', code: 'KeyS', label: 'S (-1)', scale: -1 },
      { id: 'b-lsy', device: 'gamepad', code: 'LeftStickY', label: 'Left Stick Y', scale: 1 },
    ],
  },
  {
    id: 'move_strafe',
    name: 'Strafe Right / Left',
    kind: 'axis',
    deadzone: 0.12,
    bindings: [
      { id: 'b-d', device: 'keyboard', code: 'KeyD', label: 'D (+1)', scale: 1 },
      { id: 'b-a', device: 'keyboard', code: 'KeyA', label: 'A (-1)', scale: -1 },
      { id: 'b-lsx', device: 'gamepad', code: 'LeftStickX', label: 'Left Stick X', scale: 1 },
    ],
  },
  {
    id: 'jump',
    name: 'Jump / Vault',
    kind: 'digital',
    deadzone: 0.1,
    bindings: [
      { id: 'b-space', device: 'keyboard', code: 'Space', label: 'Space' },
      { id: 'b-south', device: 'gamepad', code: 'GamepadSouth', label: 'Gamepad A / Cross' },
    ],
  },
  {
    id: 'primary_strike',
    name: 'Primary Action',
    kind: 'digital',
    deadzone: 0.15,
    bindings: [
      { id: 'b-lmb', device: 'mouse', code: 'MouseLeft', label: 'Left Click' },
      { id: 'b-r2', device: 'gamepad', code: 'TriggerR2', label: 'Right Trigger (R2)' },
    ],
  },
  {
    id: 'interact',
    name: 'Interact / Inspect',
    kind: 'digital',
    deadzone: 0.1,
    bindings: [
      { id: 'b-e', device: 'keyboard', code: 'KeyE', label: 'Key E' },
      { id: 'b-west', device: 'gamepad', code: 'GamepadWest', label: 'Gamepad X / Square' },
    ],
  },
  {
    id: 'camera_yaw',
    name: 'Camera Look Yaw',
    kind: 'axis',
    deadzone: 0.08,
    bindings: [
      { id: 'b-mdx', device: 'mouse', code: 'MouseDeltaX', label: 'Mouse Delta X', scale: 1 },
      { id: 'b-rsx', device: 'gamepad', code: 'RightStickX', label: 'Right Stick X', scale: 1 },
    ],
  },
];

export const AVAILABLE_BINDING_CHOICES: InputBinding[] = [
  { id: 'opt-shift', device: 'keyboard', code: 'ShiftLeft', label: 'Left Shift', scale: 1 },
  { id: 'opt-f', device: 'keyboard', code: 'KeyF', label: 'Key F', scale: 1 },
  { id: 'opt-q', device: 'keyboard', code: 'KeyQ', label: 'Key Q', scale: 1 },
  { id: 'opt-ctrl', device: 'keyboard', code: 'ControlLeft', label: 'Left Ctrl', scale: 1 },
  { id: 'opt-rmb', device: 'mouse', code: 'MouseRight', label: 'Right Click', scale: 1 },
  { id: 'opt-east', device: 'gamepad', code: 'GamepadEast', label: 'Gamepad B / Circle', scale: 1 },
  { id: 'opt-l2', device: 'gamepad', code: 'TriggerL2', label: 'Left Trigger (L2)', scale: 1 },
  { id: 'opt-r1', device: 'gamepad', code: 'GamepadR1', label: 'Right Bumper (R1)', scale: 1 },
];

/**
 * Deterministic deadzone rescaling with fixed quantization to 1/1000
 * so analog inputs replay identically across hardware.
 */
export function applyDeterministicDeadzone(raw: number, deadzone: number): number {
  const clamped = Math.max(-1, Math.min(1, raw));
  const abs = Math.abs(clamped);
  if (abs < deadzone) return 0;
  const rescaled = (abs - deadzone) / Math.max(0.001, 1 - deadzone);
  const signed = clamped < 0 ? -rescaled : rescaled;
  return Math.round(signed * 1000) / 1000;
}

export function evaluateActionStates(
  actions: GameActionConfig[],
  raw: RawInputState,
): EvaluatedActionState[] {
  return actions.map((action) => {
    let bestValue = 0;
    let triggeredBy: string | null = null;

    for (const binding of action.bindings) {
      let sample = 0;
      const scale = binding.scale ?? 1;

      if (binding.device === 'keyboard') {
        if (raw.pressedKeys.includes(binding.code)) {
          sample = scale;
        }
      } else if (binding.device === 'mouse') {
        if (binding.code === 'MouseDeltaX') {
          sample = applyDeterministicDeadzone(raw.mouseDeltaX / 24, action.deadzone) * scale;
        } else if (binding.code === 'MouseDeltaY') {
          sample = applyDeterministicDeadzone(raw.mouseDeltaY / 24, action.deadzone) * scale;
        } else if (raw.pressedMouseButtons.includes(binding.code)) {
          sample = scale;
        }
      } else if (binding.device === 'gamepad') {
        if (binding.code === 'LeftStickX') {
          sample = applyDeterministicDeadzone(raw.gamepadAxes.leftX, action.deadzone) * scale;
        } else if (binding.code === 'LeftStickY') {
          sample = applyDeterministicDeadzone(raw.gamepadAxes.leftY, action.deadzone) * scale;
        } else if (binding.code === 'RightStickX') {
          sample = applyDeterministicDeadzone(raw.gamepadAxes.rightX, action.deadzone) * scale;
        } else if (binding.code === 'RightStickY') {
          sample = applyDeterministicDeadzone(raw.gamepadAxes.rightY, action.deadzone) * scale;
        } else if (binding.code === 'TriggerR2') {
          sample = applyDeterministicDeadzone(raw.gamepadAxes.r2, action.deadzone);
        } else if (binding.code === 'TriggerL2') {
          sample = applyDeterministicDeadzone(raw.gamepadAxes.l2, action.deadzone);
        } else if (raw.gamepadButtons.includes(binding.code)) {
          sample = scale;
        }
      }

      if (Math.abs(sample) > Math.abs(bestValue)) {
        bestValue = Math.round(sample * 1000) / 1000;
        triggeredBy = binding.label;
      }
    }

    const active = action.kind === 'digital' ? Math.abs(bestValue) >= 0.5 : Math.abs(bestValue) > 0;
    return {
      actionId: action.id,
      name: action.name,
      kind: action.kind,
      value: bestValue,
      active,
      triggeredBy,
    };
  });
}

export function addBindingToAction(
  actions: GameActionConfig[],
  actionId: string,
  newBinding: InputBinding,
): { actions: GameActionConfig[]; error: string | null } {
  const target = actions.find((a) => a.id === actionId);
  if (!target) {
    return { actions, error: 'Action not found.' };
  }
  if (target.bindings.some((b) => b.device === newBinding.device && b.code === newBinding.code)) {
    return { actions, error: `${newBinding.label} is already bound to ${target.name}.` };
  }
  const updated = actions.map((a) =>
    a.id === actionId
      ? {
          ...a,
          bindings: [
            ...a.bindings,
            { ...newBinding, id: `${actionId}-${newBinding.code}-${a.bindings.length}` },
          ],
        }
      : a,
  );
  return { actions: updated, error: null };
}

export function removeBindingFromAction(
  actions: GameActionConfig[],
  actionId: string,
  bindingId: string,
): GameActionConfig[] {
  return actions.map((a) =>
    a.id === actionId
      ? { ...a, bindings: a.bindings.filter((b) => b.id !== bindingId) }
      : a,
  );
}

export const RUST_INPUT_ABSTRACTION_CODE = `// crates/monorok-input/src/action_map.rs
#![forbid(unsafe_code)]

/// Platform-agnostic hardware input token produced by monorok-platform HALs.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum InputSource {
    Key(KeyCode),
    MouseButton(MouseButton),
    MouseAxis(MouseAxis),
    GamepadButton(GamepadButton),
    GamepadAxis(GamepadAxis),
}

/// Fixed-tick quantized input snapshot serialized directly into deterministic replays.
#[derive(Clone, Debug)]
pub struct DeterministicInputFrame {
    pub tick: u64,
    pub actions: [i16; 32], // Normalized [-1000, +1000] fixed-point action values
}

impl ActionMap {
    pub fn bind(&mut self, action: ActionId, source: InputSource, scale: f32) {
        self.bindings.entry(action).or_default().push(Binding { source, scale });
    }

    pub fn sample_frame(&self, raw: &RawDeviceState, tick: u64) -> DeterministicInputFrame {
        let mut frame = DeterministicInputFrame { tick, actions: [0; 32] };
        for (&action, list) in &self.bindings {
            frame.actions[action.0] = evaluate_quantized(list, raw, self.deadzone(action));
        }
        frame
    }
}`;
