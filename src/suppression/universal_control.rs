//! Universal Control leaves modifier edges visible on the sending Mac.
//! Only the Mac with keyboard focus should interpret them as shortcuts.

use super::{CaptureInstant, EventTapContext, InputEvent, InputSink, Ordering};
use std::ffi::{CString, c_char};

unsafe extern "C" {
    fn notify_register_check(name: *const c_char, token: *mut i32) -> u32;
    fn notify_get_state(token: i32, state: *mut u64) -> u32;
    fn notify_cancel(token: i32) -> u32;
}

struct Token(i32);

impl Token {
    fn register() -> Option<Self> {
        // SAFETY: getuid takes no arguments and returns the current real uid.
        let uid = unsafe { libc::getuid() };
        let name = CString::new(format!(
            "user.uid.{uid}.com.apple.universalcontrol.inputstate"
        ))
        .ok()?;
        let mut token = 0;
        // SAFETY: the name and output pointer live through registration.
        if unsafe { notify_register_check(name.as_ptr(), &mut token) } != 0 {
            return None;
        }
        Some(Self(token))
    }

    fn state(&self) -> Option<u64> {
        let mut state = 0;
        // SAFETY: this thread owns the live token and the output word.
        (unsafe { notify_get_state(self.0, &mut state) } == 0).then_some(state)
    }
}

impl Drop for Token {
    fn drop(&mut self) {
        // SAFETY: this is the single owner of a successful registration.
        unsafe { notify_cancel(self.0) };
    }
}

fn away(state: Option<u64>, frontmost: impl FnOnce() -> Option<String>) -> bool {
    // Bit 1 (0x2) alone is a pointer handoff, not a keyboard handoff.
    state.map_or_else(
        || frontmost().as_deref() == Some("com.apple.universalcontrol"),
        |bits| bits & 0x1 != 0,
    )
}

pub(super) fn keyboard_away() -> bool {
    thread_local! { static TOKEN: Option<Token> = Token::register(); }
    let state = TOKEN.with(|token| token.as_ref().and_then(Token::state));
    away(state, crate::dictation::context::frontmost_bundle_id)
}

impl InputSink {
    /// Order one interruption ahead of the next local press, whether the
    /// main-thread poll or the event tap notices the handoff first.
    pub(super) fn keyboard_away(&self, read: fn() -> bool) -> bool {
        // The fallback calls AppKit; never hold a lock across it.
        let away = read();
        let mut previous = self.away.lock().unwrap_or_else(|error| error.into_inner());
        if !std::mem::replace(&mut *previous, away) && away {
            self.reset_tap.store(true, Ordering::Release);
            self.send(InputEvent::KeyboardAway, CaptureInstant::now());
        }
        away
    }
}

impl EventTapContext {
    pub(super) fn forwarding_keyboard(&self) -> bool {
        let away = self.sink.keyboard_away(self.keyboard_away);
        if self.sink.reset_tap.swap(false, Ordering::AcqRel) {
            self.shortcut_suppression
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .reset();
            self.microphone_key
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clear();
            #[cfg(hex_capture)]
            crate::screenshots::reset_tap();
        }
        away
    }
}

#[test]
fn universal_control_keyboard_bit_precedes_frontmost_fallback() {
    let uc = || Some("com.apple.universalcontrol".to_owned());
    for bits in [0, 2] {
        assert!(!away(Some(bits), uc));
        assert!(away(Some(bits | 1), || None));
    }
    assert!(away(None, uc));
    assert!(!away(None, || None));
}
