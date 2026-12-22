//! The keyboard going to another Mac (Universal Control): keys held here may
//! never send their releases.

use super::*;

impl DictationHotkey {
    /// Forgets every key held as the keyboard left.
    pub(super) fn forget_keyboard(&mut self, at: CaptureInstant) {
        self.held.clear();
        self.physical_key_downs.clear();
        self.modifier_history = ModifierHistory::reset(at);
        self.function_modifier = (at, None);
        self.chord_break_at = None;
    }

    /// Ends a held trigger without turning a short press into a lock.
    /// Hands-free (including CLI) has no release to lose and remains
    /// controllable on return.
    pub(super) fn keyboard_left(&mut self, now: CaptureInstant) -> Option<HotkeyAction> {
        self.forget_keyboard(now);
        if self.is_locked() {
            return None;
        }
        let held = self.is_holding();
        self.state = State::IDLE;
        held.then_some(HotkeyAction::Finish)
    }
}
