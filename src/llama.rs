//! Liaison avec llama.cpp (commit épinglé : `third_party/LLAMA_CPP_COMMIT`) par la coquille C++
//! `csrc/oell_shim.*`.
//!
//! * étape 2a : chargement depuis un fd, informations, tokenisation, journal ([`Model`]) ;
//! * étape 2b : contexte et génération en flux, avec annulation, réutilisation du préfixe de la KV
//!   et masquage des blocs de raisonnement ([`Context`]), puis le backend complet
//!   ([`LlamaBackend`]) qui implémente [`Backend`].
//!
//! Tout ce qui touche à l'API de llama.cpp vit dans la coquille ; ce module ne connaît que sa
//! frontière C, volontairement minuscule.

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::mem::{size_of, MaybeUninit};
use std::os::fd::{AsRawFd, IntoRawFd, OwnedFd};
use std::os::unix::ffi::OsStrExt;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::ptr::{self, NonNull};
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::{Arc, Once};
use std::time::Instant;

use crate::backend::Backend;
use crate::error::OellError;
use crate::inference::{approx_tokens, Flow, GenRequest, GenStats, Sampling, StopReason};
use crate::policy::Policy;
use crate::thermal::{gears, Gear};
use crate::vision::{sniff, ImageFormat};

mod ffi {
    use std::ffi::{c_char, c_int, c_void};

    #[repr(C)]
    pub struct OellModel {
        _private: [u8; 0],
    }

    #[repr(C)]
    pub struct OellCtx {
        _private: [u8; 0],
    }

    #[repr(C)]
    pub struct OellVision {
        _private: [u8; 0],
    }

    /// Une image encodée en mémoire (`oell_image`).
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct Image {
        pub data: *const u8,
        pub len: usize,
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

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct LoadOptions {
        pub lazy: i32,
        pub repack: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct SamplingC {
        pub temperature: f32,
        pub top_p: f32,
        pub top_k: i32,
        pub repeat_penalty: f32,
        pub suppress_channel: i32,
        pub render_special: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct GenResultC {
        pub prompt_tokens: i32,
        pub reused_tokens: i32,
        pub generated_tokens: i32,
        pub stop: i32,
        pub prefill_ms: f64,
        pub decode_ms: f64,
    }

    pub type LogFn = extern "C" fn(level: c_int, text: *const c_char, user: *mut c_void);
    pub type PieceFn = extern "C" fn(bytes: *const c_char, len: usize, user: *mut c_void) -> c_int;
    pub type CancelFn = extern "C" fn(user: *mut c_void) -> c_int;

    pub const STOP_EOG: i32 = 0;
    pub const STOP_MAX: i32 = 1;
    pub const STOP_CANCEL: i32 = 2;
    pub const STOP_CALLBACK: i32 = 3;
    pub const STOP_CTX_FULL: i32 = 4;

    extern "C" {
        pub fn oell_struct_sizes(out: *mut usize);
        pub fn oell_set_log_callback(f: Option<LogFn>, user: *mut c_void);
        pub fn oell_system_info() -> *const c_char;
        pub fn oell_model_load_fd(
            fd: c_int,
            opts: *const LoadOptions,
            err: *mut c_char,
            err_len: usize,
        ) -> *mut OellModel;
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
        pub fn oell_ctx_new(
            m: *mut OellModel,
            n_ctx: i32,
            n_threads: i32,
            err: *mut c_char,
            err_len: usize,
        ) -> *mut OellCtx;
        pub fn oell_ctx_free(c: *mut OellCtx);
        pub fn oell_ctx_n_ctx(c: *const OellCtx) -> i32;
        pub fn oell_ctx_reset(c: *mut OellCtx);
        pub fn oell_ctx_set_gears(c: *mut OellCtx, tier: *const i32, threads: *const i32, polls: *const i32);
        pub fn oell_ctx_set_threads(c: *mut OellCtx, n_threads: i32) -> c_int;
        pub fn oell_ctx_set_poll(c: *mut OellCtx, poll: i32, n_threads: i32, err: *mut c_char, err_len: usize)
            -> c_int;
        pub fn oell_warmup(c: *mut OellCtx, err: *mut c_char, err_len: usize) -> c_int;
        pub fn oell_generate(
            c: *mut OellCtx,
            prompt: *const c_char,
            prompt_len: usize,
            max_new: i32,
            sampling: *const SamplingC,
            on_piece: Option<PieceFn>,
            piece_user: *mut c_void,
            cancelled: Option<CancelFn>,
            cancel_user: *mut c_void,
            out: *mut GenResultC,
            err: *mut c_char,
            err_len: usize,
        ) -> c_int;
        pub fn oell_vision_load(
            m: *mut OellModel,
            mmproj_path: *const c_char,
            n_threads: i32,
            image_max_tokens: i32,
            err: *mut c_char,
            err_len: usize,
        ) -> *mut OellVision;
        pub fn oell_vision_free(v: *mut OellVision);
        pub fn oell_vision_image_tokens(v: *const OellVision) -> i32;
        pub fn oell_generate_mm(
            c: *mut OellCtx,
            v: *mut OellVision,
            prompt: *const c_char,
            prompt_len: usize,
            images: *const Image,
            n_images: usize,
            max_new: i32,
            sampling: *const SamplingC,
            on_piece: Option<PieceFn>,
            piece_user: *mut c_void,
            cancelled: Option<CancelFn>,
            cancel_user: *mut c_void,
            out: *mut GenResultC,
            err: *mut c_char,
            err_len: usize,
        ) -> c_int;
    }
}

/// Garde-fou : les structures partagées avec C++ doivent avoir la même taille des deux côtés.
fn check_abi() -> Result<(), OellError> {
    let mut c = [0usize; 5];
    // SAFETY : `c` est valide pour 4 `usize`.
    unsafe { ffi::oell_struct_sizes(c.as_mut_ptr()) };
    let rust = [
        size_of::<ffi::ModelInfo>(),
        size_of::<ffi::LoadOptions>(),
        size_of::<ffi::SamplingC>(),
        size_of::<ffi::GenResultC>(),
        size_of::<ffi::Image>(),
    ];
    if c != rust {
        return Err(OellError::Backend(format!(
            "disposition incompatible entre la coquille C++ {c:?} et Rust {rust:?}"
        )));
    }
    Ok(())
}

// ───────────────────────────── modèle ─────────────────────────────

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

/// Lecture à la demande des tenseurs que l'architecture marque (pour Gemma : la table d'embeddings
/// par couche, énorme mais lue ligne par ligne). Sans cela, mmap préfaute TOUT le fichier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lazy {
    /// Tout lire d'avance.
    Off,
    /// Au-delà de 4 Gio seulement (défaut de llama.cpp).
    Auto,
    /// Pour tous les tenseurs marqués.
    On,
}

impl Lazy {
    fn raw(self) -> i32 {
        match self {
            Self::Off => 0,
            Self::Auto => 1,
            Self::On => 2,
        }
    }
}

/// Réglages de chargement des poids.
///
/// Défauts « mémoire d'abord », départagés par des mesures réelles (Gemma 4 E4B Q3_K_M, téléphone
/// à 4 cœurs performants, 2 tours de 40 jetons) : `Lazy::On` + sans réempaquetage donne le
/// chargement le plus rapide (0,9 s contre 7,5 s), 770 Mo de mémoire anonyme en moins, aucun défaut
/// de page majeur et le décodage le plus rapide (5,3 jetons/s) ; le prompt va environ 10 % moins
/// vite (9 contre 10 jetons/s). Voir `docs/llama-backend.md`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoadOptions {
    pub lazy: Lazy,
    /// Réempaquetage CPU des poids : copie en mémoire anonyme (+770 Mo mesurés) pour un prompt un peu
    /// plus rapide. À réactiver sur un appareil avec i8mm si les mesures le justifient.
    pub repack: bool,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self { lazy: Lazy::On, repack: false }
    }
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
    /// Charge un GGUF avec les réglages par défaut.
    pub fn load(fd: OwnedFd) -> Result<Self, OellError> {
        Self::load_with(fd, LoadOptions::default())
    }

    /// Charge un GGUF depuis un descripteur de fichier **possédé** : il est fermé avec le modèle,
    /// ou immédiatement en cas d'échec.
    pub fn load_with(fd: OwnedFd, opts: LoadOptions) -> Result<Self, OellError> {
        install_log_bridge();
        check_abi()?;
        let raw_opts = ffi::LoadOptions { lazy: opts.lazy.raw(), repack: i32::from(opts.repack) };
        let raw_fd = fd.into_raw_fd(); // la coquille en devient propriétaire, même si elle échoue
        let mut err = [0 as c_char; 256];
        // SAFETY : `err` est valide pour `err.len()` octets ; `raw_fd` est possédé.
        let p = unsafe { ffi::oell_model_load_fd(raw_fd, &raw_opts, err.as_mut_ptr(), err.len()) };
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

// ───────────────────────────── flux UTF-8 ─────────────────────────────

/// Un jeton peut couper un caractère UTF-8 en deux : on garde la fin incomplète pour le morceau
/// suivant au lieu d'émettre des « � ».
#[derive(Default)]
struct Utf8Stream {
    pending: Vec<u8>,
}

impl Utf8Stream {
    /// Ajoute des octets ; renvoie la partie désormais complète.
    fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(s) => {
                    out.push_str(s);
                    self.pending.clear();
                    break;
                }
                Err(e) => {
                    let valid = e.valid_up_to();
                    out.push_str(&String::from_utf8_lossy(&self.pending[..valid]));
                    match e.error_len() {
                        None => {
                            // fin incomplète : on attend la suite
                            self.pending.drain(..valid);
                            break;
                        }
                        Some(n) => {
                            // octets invalides au milieu du flux : remplacés, on continue
                            out.push('\u{FFFD}');
                            self.pending.drain(..valid + n);
                        }
                    }
                }
            }
        }
        out
    }

    /// Fin de flux : ce qui reste (incomplet) devient « � ».
    fn finish(&mut self) -> String {
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}

// ───────────────────────────── contexte et génération ─────────────────────────────

/// Paramètres d'une génération.
pub struct GenParams<'a> {
    /// Prompt déjà rendu par le gabarit (sans BOS : le vocabulaire l'ajoute).
    pub prompt: &'a str,
    pub max_new: u32,
    pub sampling: &'a Sampling,
    /// Ne pas émettre les blocs de raisonnement `<|channel>…<channel|>`.
    pub suppress_thinking: bool,
    /// Écrire aussi le texte des jetons de contrôle (diagnostic).
    pub render_special: bool,
}

/// Résultat d'une génération, avec les mesures utiles au diagnostic.
#[derive(Clone, Copy, Debug)]
pub struct GenOutcome {
    pub prompt_tokens: u32,
    /// Jetons du prompt retrouvés dans la KV (préfixe commun avec le tour précédent).
    pub reused_tokens: u32,
    pub generated_tokens: u32,
    pub stop: StopReason,
    pub prefill_ms: f64,
    pub decode_ms: f64,
}

/// Contexte llama.cpp : KV + threads. Se recrée sans toucher aux poids.
pub struct Context {
    raw: NonNull<ffi::OellCtx>,
    n_ctx: u32,
    _model: Arc<Model>, // le modèle doit survivre au contexte
}

// SAFETY : un contexte n'est utilisé que par un fil à la fois (le backend est derrière un Mutex) ;
// il n'est volontairement pas `Sync`.
unsafe impl Send for Context {}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY : `raw` provient de `oell_ctx_new` et n'est libéré qu'ici.
        unsafe { ffi::oell_ctx_free(self.raw.as_ptr()) }
    }
}

struct PieceState<'a> {
    on_piece: &'a mut dyn FnMut(&str) -> Flow,
    utf8: Utf8Stream,
    panicked: bool,
    stopped: bool,
}

extern "C" fn piece_cb(bytes: *const c_char, len: usize, user: *mut c_void) -> c_int {
    // SAFETY : `user` pointe vers le `PieceState` qui vit pendant tout l'appel à `oell_generate`.
    let st = unsafe { &mut *user.cast::<PieceState<'_>>() };
    if st.panicked || st.stopped {
        return 1;
    }
    // SAFETY : la coquille transmet `len` octets valides.
    let raw = unsafe { std::slice::from_raw_parts(bytes.cast::<u8>(), len) };
    let text = st.utf8.push(raw);
    if text.is_empty() {
        return 0;
    }
    match catch_unwind(AssertUnwindSafe(|| (st.on_piece)(&text))) {
        Ok(Flow::Continue) => 0,
        Ok(Flow::Stop) => {
            st.stopped = true;
            1
        }
        Err(_) => {
            st.panicked = true;
            1
        }
    }
}

extern "C" fn cancel_cb(user: *mut c_void) -> c_int {
    // SAFETY : `user` pointe vers l'`AtomicBool` de l'appelant, valide pendant tout l'appel.
    let flag = unsafe { &*user.cast::<AtomicBool>() };
    c_int::from(flag.load(Ordering::SeqCst))
}

impl Context {
    pub fn new(model: &Arc<Model>, n_ctx: u32, n_threads: u32) -> Result<Self, OellError> {
        let n_ctx_i = i32::try_from(n_ctx).map_err(|_| OellError::InvalidArgument("n_ctx trop grand".into()))?;
        let n_threads_i =
            i32::try_from(n_threads).map_err(|_| OellError::InvalidArgument("n_threads trop grand".into()))?;
        let mut err = [0 as c_char; 256];
        // SAFETY : le modèle est valide et survit au contexte (on garde l'`Arc`).
        let p = unsafe { ffi::oell_ctx_new(model.raw.as_ptr(), n_ctx_i, n_threads_i, err.as_mut_ptr(), err.len()) };
        let raw = NonNull::new(p)
            .ok_or_else(|| OellError::Backend(format!("création du contexte : {}", cstr_lossy(&err))))?;
        // SAFETY : `raw` est un contexte valide.
        let real = unsafe { ffi::oell_ctx_n_ctx(raw.as_ptr()) };
        Ok(Self { raw, n_ctx: u32::try_from(real).unwrap_or(n_ctx), _model: model.clone() })
    }

    /// Taille réellement allouée (llama.cpp peut l'arrondir).
    pub fn n_ctx(&self) -> u32 {
        self.n_ctx
    }

    /// Suit le palier thermique pendant la génération. `tier` doit survivre aux générations de ce contexte.
    pub fn set_gears(&mut self, tier: &AtomicI32, gears: [Gear; 4]) {
        let threads = gears.map(|g| i32::try_from(g.threads).unwrap_or(1));
        let polls = gears.map(|g| i32::try_from(g.poll).unwrap_or(0));
        // SAFETY : `raw` est valide, les tableaux ont 4 éléments (copiés) et `AtomicI32` a la forme d'un `i32`.
        unsafe { ffi::oell_ctx_set_gears(self.raw.as_ptr(), tier.as_ptr(), threads.as_ptr(), polls.as_ptr()) }
    }

    /// Change le nombre de threads sans recréer le contexte : la KV est conservée.
    pub fn set_threads(&mut self, n_threads: u32) -> Result<(), OellError> {
        let n = i32::try_from(n_threads).unwrap_or(0);
        // SAFETY : `raw` est valide.
        if unsafe { ffi::oell_ctx_set_threads(self.raw.as_ptr(), n) } != 0 {
            return Err(OellError::InvalidArgument(format!("nombre de threads refusé : {n_threads}")));
        }
        Ok(())
    }

    /// Règle l'attente active des threads (0 = aucune ; défaut de ggml : 50) avec un pool de `n_threads`.
    pub fn set_poll(&mut self, poll: u32, n_threads: u32) -> Result<(), OellError> {
        let poll = i32::try_from(poll).unwrap_or(-1);
        let n = i32::try_from(n_threads).unwrap_or(0);
        let mut err = [0 as c_char; 256];
        // SAFETY : `raw` et `err` sont valides.
        if unsafe { ffi::oell_ctx_set_poll(self.raw.as_ptr(), poll, n, err.as_mut_ptr(), err.len()) } != 0 {
            return Err(OellError::Backend(format!("pool de threads : {}", cstr_lossy(&err))));
        }
        Ok(())
    }

    /// Vide la KV et le cache de préfixe : le prochain prompt sera décodé en entier.
    pub fn reset(&mut self) {
        // SAFETY : `raw` est valide.
        unsafe { ffi::oell_ctx_reset(self.raw.as_ptr()) }
    }

    /// Un décodage à blanc : les poids réellement utilisés deviennent résidents, la KV est vidée.
    pub fn warmup(&mut self) -> Result<(), OellError> {
        let mut err = [0 as c_char; 256];
        // SAFETY : `raw` et `err` sont valides.
        let rc = unsafe { ffi::oell_warmup(self.raw.as_ptr(), err.as_mut_ptr(), err.len()) };
        if rc != 0 {
            return Err(OellError::Backend(format!("échauffement : {}", cstr_lossy(&err))));
        }
        Ok(())
    }

    /// Génère en flux. `cancel` est surveillé avant chaque calcul et pendant ; `on_piece` peut
    /// renvoyer [`Flow::Stop`]. Seuls les jetons nouveaux par rapport au tour précédent sont décodés.
    pub fn generate(
        &mut self,
        p: &GenParams<'_>,
        cancel: &AtomicBool,
        on_piece: &mut dyn FnMut(&str) -> Flow,
    ) -> Result<GenOutcome, OellError> {
        self.generate_inner(p, None, &[], cancel, on_piece)
    }

    /// Comme [`Context::generate`], avec des images : le prompt contient un marqueur `<__media__>`
    /// par image, dans l'ordre. Le tour repart toujours d'une KV vide (aucun préfixe réutilisé, ni
    /// pour ce tour ni pour le suivant) ; `prefill_ms` inclut l'encodage des images.
    pub fn generate_with_images(
        &mut self,
        vision: &Vision,
        p: &GenParams<'_>,
        images: &[Vec<u8>],
        cancel: &AtomicBool,
        on_piece: &mut dyn FnMut(&str) -> Flow,
    ) -> Result<GenOutcome, OellError> {
        if images.is_empty() {
            return Err(OellError::InvalidArgument("aucune image fournie".into()));
        }
        self.generate_inner(p, Some(vision), images, cancel, on_piece)
    }

    fn generate_inner(
        &mut self,
        p: &GenParams<'_>,
        vision: Option<&Vision>,
        images: &[Vec<u8>],
        cancel: &AtomicBool,
        on_piece: &mut dyn FnMut(&str) -> Flow,
    ) -> Result<GenOutcome, OellError> {
        let s = ffi::SamplingC {
            temperature: p.sampling.temperature,
            top_p: p.sampling.top_p,
            top_k: i32::try_from(p.sampling.top_k).unwrap_or(i32::MAX),
            repeat_penalty: p.sampling.repeat_penalty,
            suppress_channel: i32::from(p.suppress_thinking),
            render_special: i32::from(p.render_special),
        };
        let mut st = PieceState { on_piece, utf8: Utf8Stream::default(), panicked: false, stopped: false };
        let mut out = ffi::GenResultC::default();
        let mut err = [0 as c_char; 256];
        let max_new = i32::try_from(p.max_new).unwrap_or(i32::MAX);
        let raw_images: Vec<ffi::Image> =
            images.iter().map(|b| ffi::Image { data: b.as_ptr(), len: b.len() }).collect();
        // SAFETY : tous les pointeurs sont valides pendant l'appel (synchrone) ; `st` et `cancel`
        // ne sont lus que par les rappels ci-dessus ; `raw_images` pointe vers `images`, qui vit
        // plus longtemps que l'appel.
        let rc = unsafe {
            match vision {
                None => ffi::oell_generate(
                    self.raw.as_ptr(),
                    p.prompt.as_ptr().cast(),
                    p.prompt.len(),
                    max_new,
                    &s,
                    Some(piece_cb),
                    ptr::addr_of_mut!(st).cast(),
                    Some(cancel_cb),
                    (cancel as *const AtomicBool).cast_mut().cast(),
                    &mut out,
                    err.as_mut_ptr(),
                    err.len(),
                ),
                Some(v) => ffi::oell_generate_mm(
                    self.raw.as_ptr(),
                    v.raw.as_ptr(),
                    p.prompt.as_ptr().cast(),
                    p.prompt.len(),
                    raw_images.as_ptr(),
                    raw_images.len(),
                    max_new,
                    &s,
                    Some(piece_cb),
                    ptr::addr_of_mut!(st).cast(),
                    Some(cancel_cb),
                    (cancel as *const AtomicBool).cast_mut().cast(),
                    &mut out,
                    err.as_mut_ptr(),
                    err.len(),
                ),
            }
        };
        if st.panicked {
            return Err(OellError::Backend("panique dans le rappel de flux".into()));
        }
        if rc != 0 {
            return Err(OellError::Backend(format!("génération : {}", cstr_lossy(&err))));
        }
        if !st.stopped {
            let tail = st.utf8.finish();
            if !tail.is_empty() {
                let _ = (st.on_piece)(&tail);
            }
        }
        let stop = match out.stop {
            ffi::STOP_EOG => StopReason::EndOfTurn,
            ffi::STOP_MAX | ffi::STOP_CTX_FULL => StopReason::MaxTokens,
            ffi::STOP_CANCEL => StopReason::Cancelled,
            ffi::STOP_CALLBACK => StopReason::Guard,
            other => return Err(OellError::Backend(format!("code d'arrêt inconnu : {other}"))),
        };
        Ok(GenOutcome {
            prompt_tokens: out.prompt_tokens.max(0) as u32,
            reused_tokens: out.reused_tokens.max(0) as u32,
            generated_tokens: out.generated_tokens.max(0) as u32,
            stop,
            prefill_ms: out.prefill_ms,
            decode_ms: out.decode_ms,
        })
    }
}

// ───────────────────────────── vision ─────────────────────────────

/// Projecteur multimodal (libmtmd) : encode les images en jetons que le modèle texte sait lire.
pub struct Vision {
    raw: NonNull<ffi::OellVision>,
    image_tokens: u32,
    _model: Arc<Model>, // le modèle texte doit survivre au projecteur
}

// SAFETY : comme `Context`, utilisé par un fil à la fois (le backend est derrière un Mutex) ;
// volontairement pas `Sync`.
unsafe impl Send for Vision {}

impl Drop for Vision {
    fn drop(&mut self) {
        // SAFETY : `raw` provient de `oell_vision_load` et n'est libéré qu'ici.
        unsafe { ffi::oell_vision_free(self.raw.as_ptr()) }
    }
}

impl Vision {
    /// Charge un projecteur depuis un CHEMIN (libmtmd n'accepte pas de descripteur).
    /// `image_max_tokens` plafonne les jetons par image (≤ 512, la taille de micro-lot du contexte).
    pub fn load(model: &Arc<Model>, mmproj: &Path, n_threads: u32, image_max_tokens: u32) -> Result<Self, OellError> {
        let c_path = CString::new(mmproj.as_os_str().as_bytes())
            .map_err(|_| OellError::InvalidArgument("chemin du projecteur invalide".into()))?;
        let threads = i32::try_from(n_threads.max(1)).unwrap_or(1);
        let max_tokens = i32::try_from(image_max_tokens).unwrap_or(0);
        let mut err = [0 as c_char; 256];
        // SAFETY : le modèle est valide et survit au projecteur (on garde l'`Arc`) ; les tampons
        // sont valides pour les tailles transmises.
        let p = unsafe {
            ffi::oell_vision_load(model.raw.as_ptr(), c_path.as_ptr(), threads, max_tokens, err.as_mut_ptr(), err.len())
        };
        let raw = NonNull::new(p)
            .ok_or_else(|| OellError::Backend(format!("chargement du projecteur : {}", cstr_lossy(&err))))?;
        // SAFETY : `raw` est un projecteur valide.
        let real = unsafe { ffi::oell_vision_image_tokens(raw.as_ptr()) };
        Ok(Self { raw, image_tokens: u32::try_from(real).unwrap_or(image_max_tokens), _model: model.clone() })
    }

    /// Plafond de jetons par image.
    pub fn image_tokens(&self) -> u32 {
        self.image_tokens
    }
}

// ───────────────────────────── backend ─────────────────────────────

/// Combien de temps le projecteur multimodal reste en mémoire. Il pèse environ sa taille en mémoire
/// anonyme (≈ 950 Mo pour Gemma 4 E4B en F16, encodeur audio compris) mais ne se recharge qu'en
/// ≈ 2 s : à la demande, c'est presque gratuit devant les 30 à 70 s que coûte une image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VisionResidency {
    /// Chargé une fois, gardé en mémoire (rapide pour des images en rafale, lourd au repos).
    Resident,
    /// Chargé pour chaque tour avec image, libéré juste après (défaut).
    OnDemand,
}

/// Réglages du backend.
#[derive(Clone, Copy, Debug)]
pub struct LlamaOptions {
    pub load: LoadOptions,
    /// Masquer les blocs de raisonnement `<|channel>…<channel|>` du modèle (défaut : oui, tant
    /// que le raisonnement n'est pas activé par l'application).
    pub suppress_thinking: bool,
    /// Diagnostic : écrire aussi le texte des jetons de contrôle.
    pub render_special: bool,
    /// Plafond de jetons par image (Gemma 4 : 70, 140 ou 280 ; au plus 512, taille de micro-lot).
    /// Chaque jeton d'image coûte autant qu'un jeton de texte au prompt (≈ 10 jetons/s mesurés).
    pub image_max_tokens: u32,
    /// Résidence du projecteur multimodal en mémoire.
    pub vision: VisionResidency,
}

impl Default for LlamaOptions {
    fn default() -> Self {
        Self {
            load: LoadOptions::default(),
            suppress_thinking: true,
            render_special: false,
            image_max_tokens: 280,
            vision: VisionResidency::OnDemand,
        }
    }
}

/// D'où se (re)charge le projecteur : un chemin, ou un descripteur gardé ouvert pour pouvoir relire
/// le fichier (libmtmd ne lit que par chemin : on passe par `/proc/self/fd/N`).
enum ProjectorSource {
    Path(PathBuf),
    Fd(OwnedFd),
}

impl ProjectorSource {
    fn path(&self) -> PathBuf {
        match self {
            Self::Path(p) => p.clone(),
            Self::Fd(fd) => PathBuf::from(format!("/proc/self/fd/{}", fd.as_raw_fd())),
        }
    }
}

/// Mesures de la dernière génération.
pub type RunMetrics = GenOutcome;

/// Backend d'inférence réel : implémente [`Backend`] avec llama.cpp (texte et images).
pub struct LlamaBackend {
    opts: LlamaOptions,
    model: Option<Arc<Model>>,
    ctx: Option<Context>,
    /// Projecteur actuellement en mémoire (toujours `None` au repos en mode `OnDemand`).
    vision: Option<Vision>,
    /// Source du projecteur : il reste rechargeable même quand `vision` est `None`.
    projector: Option<ProjectorSource>,
    projector_loads: u32,
    /// Threads de la dernière politique appliquée (le projecteur est chargé avec).
    n_threads: u32,
    /// Palier thermique partagé avec l'application.
    tier: Option<Arc<AtomicI32>>,
    last: Option<RunMetrics>,
}

impl LlamaBackend {
    pub fn new(opts: LlamaOptions) -> Self {
        Self {
            opts,
            model: None,
            ctx: None,
            vision: None,
            projector: None,
            projector_loads: 0,
            n_threads: 4,
            tier: None,
            last: None,
        }
    }

    /// Mesures de la dernière génération (jetons réutilisés, durées…).
    pub fn last_run(&self) -> Option<&RunMetrics> {
        self.last.as_ref()
    }

    /// Le modèle chargé, s'il y en a un (informations, tokenisation).
    pub fn model(&self) -> Option<&Arc<Model>> {
        self.model.as_ref()
    }

    /// Vrai si un projecteur multimodal est disponible : en mémoire, ou rechargeable à la demande.
    pub fn has_vision(&self) -> bool {
        self.projector.is_some()
    }

    /// Vrai si le projecteur occupe actuellement la mémoire.
    pub fn vision_loaded(&self) -> bool {
        self.vision.is_some()
    }

    /// Nombre de chargements du projecteur depuis le début (vérification initiale comprise).
    pub fn projector_loads(&self) -> u32 {
        self.projector_loads
    }

    /// Libère la mémoire du projecteur ; il se rechargera tout seul au prochain tour avec image.
    /// À appeler quand le système demande de la mémoire.
    pub fn unload_projector(&mut self) {
        if self.vision.take().is_some() {
            log::info!("[oell] projecteur libéré (rechargé au prochain tour avec image)");
        }
    }

    /// Charge un projecteur depuis un chemin (utile hors descripteur, par exemple dans les tests).
    pub fn load_projector_path(&mut self, path: &Path) -> Result<(), OellError> {
        self.attach_projector(ProjectorSource::Path(path.to_owned()))
    }

    fn attach_projector(&mut self, source: ProjectorSource) -> Result<(), OellError> {
        if self.model.is_none() {
            return Err(OellError::Backend("aucun modèle chargé".into()));
        }
        if self.projector.is_some() {
            return Err(OellError::Backend("un projecteur est déjà chargé".into()));
        }
        // Chargé une fois pour vérifier qu'il convient au modèle : mieux vaut l'erreur tout de suite
        // qu'au premier tour avec image.
        self.projector = Some(source);
        if let Err(e) = self.ensure_vision() {
            self.projector = None;
            return Err(e);
        }
        if self.opts.vision == VisionResidency::OnDemand {
            self.vision = None;
            log::info!("[oell] projecteur vérifié puis libéré : il sera chargé à la demande");
        }
        Ok(())
    }

    /// Garantit que le projecteur est en mémoire (le recharge au besoin).
    fn ensure_vision(&mut self) -> Result<(), OellError> {
        if self.vision.is_some() {
            return Ok(());
        }
        let model = self.model.clone().ok_or_else(|| OellError::Backend("aucun modèle chargé".into()))?;
        let path = self
            .projector
            .as_ref()
            .ok_or_else(|| OellError::Backend("images : aucun projecteur multimodal n'est chargé".into()))?
            .path();
        let t0 = Instant::now();
        let vision = Vision::load(&model, &path, self.n_threads, self.opts.image_max_tokens)?;
        self.projector_loads += 1;
        log::info!("[oell] projecteur chargé en {:.0} ms", t0.elapsed().as_secs_f64() * 1000.0);
        self.vision = Some(vision);
        Ok(())
    }
}

fn rate(tokens: u32, ms: f64) -> f64 {
    if ms > 0.0 {
        f64::from(tokens) * 1000.0 / ms
    } else {
        0.0
    }
}

impl Backend for LlamaBackend {
    fn set_thermal_tier(&mut self, tier: Arc<AtomicI32>) {
        self.tier = Some(tier);
    }

    fn set_image_tokens(&mut self, tokens: u32) {
        if tokens != self.opts.image_max_tokens {
            self.opts.image_max_tokens = tokens;
            self.unload_projector(); // le plafond est fixé au chargement du projecteur
        }
    }

    fn unload_vision(&mut self) {
        self.unload_projector();
    }

    fn cost_model(&self) -> Option<crate::policy::CostModel> {
        Some(crate::policy::CostModel::gemma4_e4b())
    }

    /// Gabarit de la famille reconnue dans le vocabulaire du modèle chargé : Gemma 1 à 3
    /// (`<start_of_turn>`). `None` (Gemma 4, famille inconnue, aucun modèle) → repli sur
    /// `template::Gemma4Template`, rendu inchangé.
    fn render_chat(&self, msgs: &[crate::template::Message]) -> Option<String> {
        use crate::template::{ChatFormat, GemmaClassicTemplate};
        let model = self.model.as_ref()?;
        // Un marqueur est un jeton de contrôle s'il se tokenise en un seul jeton dont le texte
        // est lui-même (le vocabulaire le connaît, il n'est pas découpé en morceaux).
        let is_control = |marker: &str| {
            let ids = model.tokenize(marker, false, true).unwrap_or_default();
            ids.len() == 1 && model.piece_lossy(ids[0], true).is_some_and(|(s, _)| s == marker)
        };
        match ChatFormat::detect(is_control) {
            // `false` : le BOS est ajouté par la tokenisation (`add_special`), comme pour Gemma 4.
            Some(ChatFormat::GemmaClassic) => Some(GemmaClassicTemplate.render(msgs, false)),
            _ => None,
        }
    }

    fn load_model(&mut self, fd: OwnedFd) -> Result<(), OellError> {
        if self.model.is_some() {
            return Err(OellError::Backend("un modèle est déjà chargé".into()));
        }
        self.model = Some(Arc::new(Model::load_with(fd, self.opts.load)?));
        Ok(())
    }

    fn load_projector(&mut self, mmproj: OwnedFd) -> Result<(), OellError> {
        // libmtmd lit le projecteur par son chemin : on rouvre le descripteur par /proc/self/fd. Cela
        // exige que le fichier soit rouvrable par son chemin (fichier ordinaire, ou privé à
        // l'application). Côté Android, un document choisi par SAF doit d'abord être copié dans le
        // stockage privé de l'application, puis son descripteur transmis ici. Le descripteur reste
        // ouvert dans le backend : c'est lui qui permet de recharger le projecteur à la demande.
        self.attach_projector(ProjectorSource::Fd(mmproj))
    }

    fn rebuild_context(&mut self, policy: &Policy) -> Result<(), OellError> {
        let model = self.model.clone().ok_or_else(|| OellError::Backend("aucun modèle chargé".into()))?;
        // L'ancien contexte est libéré AVANT d'allouer le nouveau : le pic mémoire est un maximum,
        // pas une somme. Les poids (et le projecteur) ne sont jamais touchés.
        self.ctx = None;
        self.ctx = Some(Context::new(&model, policy.n_ctx, policy.n_threads)?);
        self.n_threads = policy.n_threads;
        Ok(())
    }

    fn warmup(&mut self) -> Result<(), OellError> {
        self.ctx.as_mut().ok_or_else(|| OellError::Backend("aucun contexte".into()))?.warmup()
    }

    fn generate(
        &mut self,
        req: &GenRequest,
        cancel: &AtomicBool,
        on_piece: &mut dyn FnMut(&str) -> Flow,
    ) -> Result<GenStats, OellError> {
        if self.ctx.is_none() {
            return Err(OellError::Backend("aucun contexte : rebuild_context d'abord".into()));
        }
        if !req.images.is_empty() {
            if self.projector.is_none() {
                return Err(OellError::Backend("images : aucun projecteur multimodal n'est chargé".into()));
            }
            // libmtmd décode JPEG, PNG, BMP et GIF ; le WebP exigerait ffmpeg (absent d'Android).
            if req.images.iter().any(|b| sniff(b) == Some(ImageFormat::Webp)) {
                return Err(OellError::InvalidArgument(
                    "le WebP n'est pas pris en charge : convertir l'image en JPEG ou PNG".into(),
                ));
            }
            self.ensure_vision()?; // rechargé ici s'il avait été libéré
        }
        let params = GenParams {
            prompt: &req.prompt,
            max_new: req.max_new_tokens,
            sampling: &req.sampling,
            suppress_thinking: self.opts.suppress_thinking,
            render_special: self.opts.render_special,
        };
        if let (Some(ctx), Some(tier)) = (self.ctx.as_mut(), self.tier.as_ref()) {
            ctx.set_gears(tier, gears(self.n_threads));
        }
        let result = match (self.ctx.as_mut(), self.vision.as_ref()) {
            (Some(ctx), Some(vision)) if !req.images.is_empty() => {
                ctx.generate_with_images(vision, &params, &req.images, cancel, on_piece)
            }
            (Some(ctx), _) => ctx.generate(&params, cancel, on_piece),
            (None, _) => Err(OellError::Backend("aucun contexte".into())),
        };
        if !req.images.is_empty() && self.opts.vision == VisionResidency::OnDemand {
            self.unload_projector(); // succès ou échec : la mémoire du projecteur est rendue
        }
        let out = result?;
        let decoded = out.prompt_tokens.saturating_sub(out.reused_tokens);
        log::info!(
            "[oell] génération : prompt {} jetons (dont {} réutilisés) : {} décodés en {:.0} ms ({:.1} jetons/s) | {} jetons générés en {:.0} ms ({:.2} jetons/s) | arrêt : {:?}",
            out.prompt_tokens,
            out.reused_tokens,
            decoded,
            out.prefill_ms,
            rate(decoded, out.prefill_ms),
            out.generated_tokens,
            out.decode_ms,
            rate(out.generated_tokens, out.decode_ms),
            out.stop
        );
        self.last = Some(out);
        Ok(GenStats { prompt_tokens: out.prompt_tokens, generated_tokens: out.generated_tokens, stop: out.stop })
    }

    fn count_tokens(&self, text: &str) -> u32 {
        match &self.model {
            Some(m) => m.count_tokens(text).unwrap_or_else(|_| approx_tokens(text)),
            None => approx_tokens(text),
        }
    }

    fn image_tokens(&self) -> u32 {
        self.vision.as_ref().map_or(self.opts.image_max_tokens, Vision::image_tokens)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn feed(chunks: &[&[u8]]) -> (String, String) {
        let mut s = Utf8Stream::default();
        let mut out = String::new();
        for c in chunks {
            out.push_str(&s.push(c));
        }
        (out, s.finish())
    }

    #[test]
    fn utf8_plain_ascii_passes_through() {
        assert_eq!(feed(&[b"Bon", b"jour"]), ("Bonjour".to_owned(), String::new()));
    }

    #[test]
    fn utf8_two_byte_char_split_across_pieces() {
        let e = "é".as_bytes(); // C3 A9
        assert_eq!(feed(&[b"caf", &e[..1], &e[1..]]), ("café".to_owned(), String::new()));
    }

    #[test]
    fn utf8_emoji_split_at_every_boundary() {
        let e = "😀".as_bytes(); // F0 9F 98 80
        for cut in 1..4 {
            assert_eq!(feed(&[&e[..cut], &e[cut..]]), ("😀".to_owned(), String::new()), "coupure à {cut}");
        }
        assert_eq!(feed(&[&e[..1], &e[1..2], &e[2..3], &e[3..]]), ("😀".to_owned(), String::new()));
    }

    #[test]
    fn utf8_nothing_is_emitted_until_the_char_is_complete() {
        let mut s = Utf8Stream::default();
        let e = "é".as_bytes();
        assert_eq!(s.push(&e[..1]), "");
        assert_eq!(s.push(&e[1..]), "é");
    }

    #[test]
    fn utf8_invalid_bytes_are_replaced_and_the_stream_continues() {
        assert_eq!(feed(&[b"a", &[0xFF], b"b"]), ("a\u{FFFD}b".to_owned(), String::new()));
    }

    #[test]
    fn utf8_incomplete_tail_becomes_a_replacement_char_at_the_end() {
        let e = "é".as_bytes();
        assert_eq!(feed(&[b"x", &e[..1]]), ("x".to_owned(), "\u{FFFD}".to_owned()));
    }

    #[test]
    fn the_projector_is_loaded_on_demand_by_default() {
        assert_eq!(LlamaOptions::default().vision, VisionResidency::OnDemand);
    }

    #[test]
    fn default_load_options_are_memory_first() {
        let d = LoadOptions::default();
        assert_eq!(d.lazy, Lazy::On);
        assert!(!d.repack);
    }

    #[test]
    fn rate_handles_zero_duration() {
        assert_eq!(rate(10, 0.0), 0.0);
        assert!((rate(10, 500.0) - 20.0).abs() < 1e-9);
    }
}
