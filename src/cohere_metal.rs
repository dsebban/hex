//! Cohere Transcribe 2.0 Nano on cohere-metal, a Swift and Metal engine
//! (vendor/cohere-metal, MIT) that runs beside transcribe.cpp on macOS 26 and
//! later.
//!
//! Hex downloads one file, the 8-bit weights. The small files that describe
//! them and the engine's kernels ship inside Hex; loading lays all of them out
//! as the folder the engine reads, with the weights linked in.

use std::ffi::{CStr, CString, c_char, c_float, c_int, c_void};
use std::fs;
use std::path::{Path, PathBuf};
use std::ptr;

use color_eyre::eyre::{Result, WrapErr, eyre};

use crate::transcription::Transcript;
use crate::transcription::models::{TranscriptionSelection, model_path, models_dir, validate};

unsafe extern "C" {
    fn hex_cohere_metal_supported() -> c_int;
    fn hex_cohere_metal_load(folder: *const c_char, error: *mut *mut c_char) -> *mut c_void;
    fn hex_cohere_metal_warm(session: *mut c_void, error: *mut *mut c_char) -> c_int;
    fn hex_cohere_metal_transcribe(
        session: *mut c_void,
        samples: *const c_float,
        count: usize,
        language: *const c_char,
        timed: c_int,
        error: *mut *mut c_char,
    ) -> *mut c_char;
    fn hex_cohere_metal_release(session: *mut c_void);
    fn hex_cohere_metal_free_string(string: *mut c_char);
}

/// What the engine reads beside `weights.bin`.
const FILES: &[(&str, &[u8])] = &[
    (
        "index.json",
        include_bytes!("../vendor/cohere-metal/nano-q8q4/index.json"),
    ),
    (
        "vocab.json",
        include_bytes!("../vendor/cohere-metal/nano-q8q4/vocab.json"),
    ),
    (
        "alignment.json",
        include_bytes!("../vendor/cohere-metal/nano-q8q4/alignment.json"),
    ),
    (
        "Kernels.metal",
        include_bytes!("../vendor/cohere-metal/Sources/CohereMetal/Kernels.metal"),
    ),
    (
        "Alignment.metal",
        include_bytes!("../vendor/cohere-metal/Sources/CohereMetal/Alignment.metal"),
    ),
];

/// Whether this Mac can run it: an Apple silicon Mac on macOS 26 or later.
pub fn supported() -> bool {
    cfg!(target_arch = "aarch64") && unsafe { hex_cohere_metal_supported() } != 0
}

pub struct CohereMetal {
    session: *mut c_void,
    selection: TranscriptionSelection,
}

// The engine runs one call at a time, on the thread that owns this value.
unsafe impl Send for CohereMetal {}

impl CohereMetal {
    pub fn load(selection: &TranscriptionSelection) -> Result<Self> {
        let model = validate(selection)?;
        let weights = model_path(&model)?;
        if !weights.is_file() {
            return Err(eyre!("{} is not installed", model.name));
        }
        let folder = models_dir()?.join("cohere-metal-nano");
        lay_out(&folder, &weights)?;
        let path = CString::new(folder.to_string_lossy().as_bytes())?;
        let mut error = ptr::null_mut();
        let session = unsafe { hex_cohere_metal_load(path.as_ptr(), &mut error) };
        if session.is_null() {
            return Err(take_error(error));
        }
        Ok(Self {
            session,
            selection: selection.clone(),
        })
    }

    pub fn selection(&self) -> &TranscriptionSelection {
        &self.selection
    }

    pub fn matches_selection(&self, selection: &TranscriptionSelection) -> bool {
        &self.selection == selection
    }

    pub fn prewarm(&mut self) -> Result<()> {
        let mut error = ptr::null_mut();
        if unsafe { hex_cohere_metal_warm(self.session, &mut error) } == 0 {
            return Err(take_error(error));
        }
        Ok(())
    }

    /// `samples` in `language`, or in the selection's when `None`; `timed`
    /// also times every word.
    pub fn transcribe(
        &mut self,
        samples: &[f32],
        language: Option<&str>,
        timed: bool,
    ) -> Result<Transcript> {
        let language = language.unwrap_or(&self.selection.language);
        let code = CString::new(language)?;
        let mut error = ptr::null_mut();
        let json = unsafe {
            hex_cohere_metal_transcribe(
                self.session,
                samples.as_ptr(),
                samples.len(),
                code.as_ptr(),
                timed.into(),
                &mut error,
            )
        };
        if json.is_null() {
            return Err(take_error(error));
        }
        let decoded =
            serde_json::from_slice::<Transcript>(unsafe { CStr::from_ptr(json) }.to_bytes());
        unsafe { hex_cohere_metal_free_string(json) };
        // The engine takes no vocabulary, so it is corrected afterwards, as
        // Apple Speech's text is.
        let mut transcript = decoded?;
        crate::dictation::vocabulary::correct_spellings_only(&mut transcript);
        crate::dictation::vocabulary::correct_sound_alikes_in(&mut transcript, language);
        Ok(transcript)
    }
}

impl Drop for CohereMetal {
    fn drop(&mut self) {
        unsafe { hex_cohere_metal_release(self.session) };
    }
}

/// Writes the engine's folder: [`FILES`], and `weights.bin` as a link to the
/// downloaded weights.
fn lay_out(folder: &Path, weights: &Path) -> Result<()> {
    fs::create_dir_all(folder)
        .wrap_err_with(|| format!("could not create {}", folder.display()))?;
    for (name, bytes) in FILES {
        let path = folder.join(name);
        if fs::read(&path).ok().as_deref() != Some(*bytes) {
            crate::durable::write(&path, bytes)?;
        }
    }
    let link: PathBuf = folder.join("weights.bin");
    if fs::read_link(&link).ok().as_deref() != Some(weights) {
        let _ = fs::remove_file(&link);
        std::os::unix::fs::symlink(weights, &link)
            .wrap_err_with(|| format!("could not link {}", link.display()))?;
    }
    Ok(())
}

fn take_error(error: *mut c_char) -> color_eyre::Report {
    if error.is_null() {
        return eyre!("cohere-metal failed without an error");
    }
    let message = unsafe { CStr::from_ptr(error) }
        .to_string_lossy()
        .into_owned();
    unsafe { hex_cohere_metal_free_string(error) };
    eyre!(message)
}
