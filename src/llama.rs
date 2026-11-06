//! Liaison avec llama.cpp (commit épinglé : `third_party/LLAMA_CPP_COMMIT`) par la coquille C++
//! `csrc/oell_shim.*` — étape 2a : chargement depuis un fd, informations, tokenisation, journal.
//!
//! Tout ce qui touche à l'API de llama.cpp vit dans la coquille ; ce module ne connaît que sa
//! frontière C, volontairement minuscule. Les étapes suivantes y ajouteront le contexte, la
//! génération et le projecteur multimodal.

use std::ffi::{c_char, c_int, c_void, CStr};
use std::mem::{size_of, MaybeUninit};
use std::os::fd::{IntoRawFd, OwnedFd};
use std::ptr::{self, NonNull};
use std::sync::Once;

use crate::error::OellError;

mod ffi {
    use std::ffi::{c_char, c_int, c_void};

    #[repr(C)]
    pub struct OellModel {
        _private: [u8; 0],
    }

    /// Doit rester identique, champ pour champ, à `oell_model_info` (csrc/oell_shim.h).
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct ModelInfo {
        pub n_layer: i32,
        pub n_embd: i32,
        pub n_head_kv: i32,
        pub n_ctx_train: i32,
        pub n_swa: i32,
        pub n_vocab: i32,
        pub bos: i32,
        pub eos: i32,
        pub eot: i32,
        pub has_chat_template: i32,
        pub n_control: i32,
        pub n_user_defined: i32,
        pub tensors_bytes: u64,
        pub n_params: u64,
        pub desc: [c_char; 128],
    }

    pub type LogFn = extern "C" fn(level: c_int, text: *const c_char, user: *mut c_void);

    extern "C" {
        pub fn oell_model_info_size() -> usize;
        pub fn oell_set_log_callback(f: Option<LogFn>, user: *mut c_void);
        pub fn oell_system_info() -> *const c_char;
        pub fn oell_model_load_fd(fd: c_int, err: *mut c_char, err_len: usize) -> *mut OellModel;
        pub fn oell_model_free(m: *mut OellModel);
        pub fn oell_model_info_get(m: *const OellModel, out: *mut ModelInfo) -> c_int;
        pub fn oell_chat_template(m: *const OellModel, buf: *mut c_char, cap: usize) -> i32;
        pub fn oell_tokenize(
            m: *const OellModel,
            text: *const c_char,
            len: usize,
            add_special: bool,
            parse_special: bool,
            out: *mut i32,
            cap: i32,
        ) -> i32;
        pub fn oell_token_piece(
            m: *const OellModel,
            token: i32,
            buf: *mut c_char,
            cap: i32,
            special: bool,
            kind: *mut i32,
        ) -> i32;
    }
}

/// Nature d'un jeton, telle que la coquille la rapporte.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenKind {
    Normal,
    Control,
    UserDefined,
    Other,
}

impl TokenKind {
    fn from_raw(k: i32) -> Self {
        match k {
            0 => Self::Normal,
            1 => Self::Control,
            2 => Self::UserDefined,
            _ => Self::Other,
        }
    }

    /// Vrai pour un jeton qui, tokenisé avec `parse_special = true`, prend un sens structurel
    /// (début ou fin de tour, image…) : c'est ce qu'un texte d'utilisateur ne doit jamais produire.
    pub fn is_special(self) -> bool {
        matches!(self, Self::Control | Self::UserDefined)
    }
}

#[derive(Clone, Debug)]
pub struct ModelInfo {
    pub desc: String,
    pub n_layer: i32,
    pub n_embd: i32,
    pub n_head_kv: i32,
    pub n_ctx_train: i32,
    /// Fenêtre d'attention locale (0 si le modèle n'en a pas).
    pub n_swa: i32,
    pub n_vocab: i32,
    pub bos: i32,
    pub eos: i32,
    pub eot: i32,
    pub has_chat_template: bool,
    pub n_control: i32,
    pub n_user_defined: i32,
    pub tensors_bytes: u64,
    pub n_params: u64,
}

/// Modèle GGUF chargé (poids mappés en mémoire, lecture seule). Immuable après chargement.
pub struct Model {
    raw: NonNull<ffi::OellModel>,
}

// SAFETY : après chargement, le modèle et son vocabulaire ne sont lus que par des fonctions
// const de llama.cpp (tokenisation, métadonnées) ; aucun état mutable n'est partagé.
unsafe impl Send for Model {}
unsafe impl Sync for Model {}

impl Drop for Model {
    fn drop(&mut self) {
        // SAFETY : `raw` provient de `oell_model_load_fd` et n'est libéré qu'ici.
        unsafe { ffi::oell_model_free(self.raw.as_ptr()) }
    }
}

impl Model {
    /// Charge un GGUF depuis un descripteur de fichier **possédé** : il est fermé avec le modèle,
    /// ou immédiatement en cas d'échec.
    pub fn load(fd: OwnedFd) -> Result<Self, OellError> {
        install_log_bridge();
        // Garde-fou : la structure partagée avec C++ doit avoir la même taille des deux côtés.
        // SAFETY : fonction pure sans argument.
        let c_size = unsafe { ffi::oell_model_info_size() };
        if c_size != size_of::<ffi::ModelInfo>() {
            return Err(OellError::Backend(format!(
                "disposition incompatible entre la coquille C++ ({c_size} octets) et Rust ({} octets)",
                size_of::<ffi::ModelInfo>()
            )));
        }
        let raw_fd = fd.into_raw_fd(); // la coquille en devient propriétaire, même si elle échoue
        let mut err = [0 as c_char; 256];
        // SAFETY : `err` est valide pour `err.len()` octets ; `raw_fd` est possédé.
        let p = unsafe { ffi::oell_model_load_fd(raw_fd, err.as_mut_ptr(), err.len()) };
        match NonNull::new(p) {
            Some(raw) => Ok(Self { raw }),
            None => Err(OellError::Backend(format!("chargement du modèle : {}", cstr_lossy(&err)))),
        }
    }

    pub fn info(&self) -> Result<ModelInfo, OellError> {
        let mut raw = MaybeUninit::<ffi::ModelInfo>::zeroed();
        // SAFETY : `raw` est valide en écriture ; la coquille remplit toute la structure.
        let rc = unsafe { ffi::oell_model_info_get(self.raw.as_ptr(), raw.as_mut_ptr()) };
        if rc != 0 {
            return Err(OellError::Backend("lecture des informations du modèle impossible".into()));
        }
        // SAFETY : initialisée à zéro (valide pour des entiers) puis remplie par la coquille.
        let r = unsafe { raw.assume_init() };
        Ok(ModelInfo {
            desc: cstr_lossy(&r.desc),
            n_layer: r.n_layer,
            n_embd: r.n_embd,
            n_head_kv: r.n_head_kv,
            n_ctx_train: r.n_ctx_train,
            n_swa: r.n_swa,
            n_vocab: r.n_vocab,
            bos: r.bos,
            eos: r.eos,
            eot: r.eot,
            has_chat_template: r.has_chat_template != 0,
            n_control: r.n_control,
            n_user_defined: r.n_user_defined,
            tensors_bytes: r.tensors_bytes,
            n_params: r.n_params,
        })
    }

    /// Gabarit de chat (Jinja) embarqué dans le GGUF, s'il y en a un.
    pub fn chat_template(&self) -> Option<String> {
        // SAFETY : un tampon nul de capacité 0 demande seulement la longueur.
        let n = unsafe { ffi::oell_chat_template(self.raw.as_ptr(), ptr::null_mut(), 0) };
        if n < 0 {
            return None;
        }
        let mut buf = vec![0u8; n as usize + 1];
        // SAFETY : `buf` est valide pour `buf.len()` octets.
        let m = unsafe { ffi::oell_chat_template(self.raw.as_ptr(), buf.as_mut_ptr().cast(), buf.len()) };
        if m < 0 {
            return None;
        }
        buf.truncate(n as usize);
        Some(String::from_utf8_lossy(&buf).into_owned())
    }

    /// `add_special` : ajoute le BOS du vocabulaire. `parse_special` : interprète `<|turn>` & co
    /// comme de vrais jetons de contrôle (à n'utiliser que sur du texte déjà neutralisé).
    pub fn tokenize(&self, text: &str, add_special: bool, parse_special: bool) -> Result<Vec<i32>, OellError> {
        let call = |buf: &mut Vec<i32>| -> i32 {
            // SAFETY : `text` et `buf` sont valides pour les longueurs transmises.
            unsafe {
                ffi::oell_tokenize(
                    self.raw.as_ptr(),
                    text.as_ptr().cast(),
                    text.len(),
                    add_special,
                    parse_special,
                    buf.as_mut_ptr(),
                    buf.len() as i32,
                )
            }
        };
        let mut buf = vec![0i32; text.len() + 8]; // au plus un jeton par octet, plus les jetons spéciaux
        let mut n = call(&mut buf);
        if n < 0 && n != i32::MIN {
            buf = vec![0i32; n.unsigned_abs() as usize];
            n = call(&mut buf);
        }
        if n < 0 {
            return Err(OellError::Backend("tokenisation impossible".into()));
        }
        buf.truncate(n as usize);
        Ok(buf)
    }

    /// Nombre de jetons du texte, au sens du vrai vocabulaire (sans interpréter les jetons spéciaux).
    pub fn count_tokens(&self, text: &str) -> Result<u32, OellError> {
        self.tokenize(text, false, false).map(|t| t.len() as u32)
    }

    /// Octets d'un jeton et sa nature. `special = true` rend aussi le texte des jetons de contrôle.
    /// `None` si l'identifiant est hors vocabulaire.
    pub fn piece(&self, token: i32, special: bool) -> Option<(Vec<u8>, TokenKind)> {
        let mut kind = 0i32;
        let mut buf = vec![0u8; 32];
        let call = |buf: &mut Vec<u8>, kind: &mut i32| -> i32 {
            // SAFETY : `buf` et `kind` sont valides pour les tailles transmises.
            unsafe {
                ffi::oell_token_piece(
                    self.raw.as_ptr(),
                    token,
                    buf.as_mut_ptr().cast(),
                    buf.len() as i32,
                    special,
                    kind,
                )
            }
        };
        let mut n = call(&mut buf, &mut kind);
        if n < 0 && n != i32::MIN {
            buf = vec![0u8; n.unsigned_abs() as usize];
            n = call(&mut buf, &mut kind);
        }
        if n < 0 {
            return None;
        }
        buf.truncate(n as usize);
        Some((buf, TokenKind::from_raw(kind)))
    }

    /// Comme [`Model::piece`], en texte (les octets invalides deviennent « � »).
    pub fn piece_lossy(&self, token: i32, special: bool) -> Option<(String, TokenKind)> {
        self.piece(token, special).map(|(b, k)| (String::from_utf8_lossy(&b).into_owned(), k))
    }
}

/// Fonctionnalités CPU vues par llama.cpp (NEON, DOTPROD, i8mm…), une ligne.
pub fn system_info() -> String {
    install_log_bridge();
    // SAFETY : renvoie une chaîne statique ou interne, valide pendant l'appel.
    unsafe { cstr_ptr_lossy(ffi::oell_system_info()) }
}

/// Redirige le journal de llama.cpp vers le crate `log` (cible « llama »). Idempotent.
/// Niveaux : debug → trace, info → debug (llama.cpp est très bavard au chargement), warn, error.
pub fn install_log_bridge() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        // SAFETY : `log_cb` est une fonction `extern "C"` statique ; `user` n'est pas utilisé.
        unsafe { ffi::oell_set_log_callback(Some(log_cb), ptr::null_mut()) }
    });
}

extern "C" fn log_cb(level: c_int, text: *const c_char, _user: *mut c_void) {
    // SAFETY : la coquille transmet une chaîne C valide pour la durée de l'appel.
    let s = unsafe { cstr_ptr_lossy(text) };
    let s = s.trim_end_matches(['\n', '\r']);
    if s.is_empty() {
        return;
    }
    let lvl = match level {
        0 => log::Level::Trace,
        1 => log::Level::Debug,
        2 => log::Level::Warn,
        _ => log::Level::Error,
    };
    log::log!(target: "llama", lvl, "{s}");
}

fn cstr_lossy(buf: &[c_char]) -> String {
    // SAFETY : les tampons passés à la coquille sont initialisés à zéro, donc terminés par NUL.
    unsafe { cstr_ptr_lossy(buf.as_ptr()) }
}

/// # Safety
/// `p` est nul ou pointe vers une chaîne C terminée par NUL.
unsafe fn cstr_ptr_lossy(p: *const c_char) -> String {
    if p.is_null() {
        String::new()
    } else {
        CStr::from_ptr(p).to_string_lossy().into_owned()
    }
}
