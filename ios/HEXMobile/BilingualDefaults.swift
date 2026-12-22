import Foundation

/// What Hex Hebrew sets once, on the first launch of the build that brought the Hebrew and
/// English pair, so it works without a visit to Settings. Anything changed after it stays.
nonisolated enum BilingualDefaults {
    static let appliedKey = "hexHebrew.bilingualDefaults.applied"

    static func applyOnce(defaults: UserDefaults? = KeyboardBridge.sharedDefaults) {
        guard let defaults, !defaults.bool(forKey: appliedKey) else { return }
        defaults.set(true, forKey: appliedKey)

        // No earlier choice in Labs › Speech model dictated both languages well.
        defaults.set(false, forKey: LabsSpeechModel.cohereMetalKey)
        CohereNanoSettings(defaults: defaults).isEnabled = true

        // The space bar switches between the two.
        let languages = LanguageSettings(defaults: defaults)
        let picked = languages.keyboardLanguages
        languages.keyboardLanguages = (picked.isEmpty ? [.english] : picked) + [.hebrew]

        // Calmer autocorrect: plain spelling fixes stay, while the two that guess from context and
        // from where the finger landed, and may rewrite a word already typed, wait to be turned on.
        for key in [FullKeyboardSettings.Key.smartContextAutocorrect, FullKeyboardSettings.Key.spatialAutocorrect]
        where defaults.object(forKey: key) == nil {
            defaults.set(false, forKey: key)
        }
    }
}
