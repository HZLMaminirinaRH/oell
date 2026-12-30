//! oell_core — cœur Rust d'oell (moteur d'inférence GGUF multimodal adaptatif, Android).
//!
//! Ce fichier est la frontière JNI. Il reste volontairement mince :
//! * un **registre de handles** (identifiants opaques, pas de pointeurs bruts) : un handle périmé
//!   ou doublement libéré donne une erreur, jamais un comportement indéfini ;
//! * aucune panique ne franchit la frontière (`catch_unwind`) et aucune erreur n'est déguisée en
//!   texte : toute erreur devient une exception Java typée ;
//! * le descripteur de fichier transmis par Kotlin (`detachFd`) est pris en charge immédiatement
//!   (`OwnedFd`) : il est fermé sur tous les chemins d'erreur.

pub mod adaptive;
pub mod backend;
pub mod circuit;
pub mod device;
pub mod error;
pub mod gguf;
pub mod inference;
#[cfg(feature = "llama")]
pub mod llama;
#[cfg(feature = "mistralrs")]
pub mod mistralrs;
pub mod model;
pub mod ocrprep;
pub mod policy;
pub mod recall;
pub mod template;
pub mod thermal;
pub mod vision;

#[cfg(test)]
mod testutil;

use std::collections::HashMap;
use std::os::fd::{FromRawFd, OwnedFd};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use jni::objects::{JByteArray, JClass, JObject, JString, JValue};
use jni::sys::{jboolean, jfloat, jint, jlong, jstring, JNI_FALSE, JNI_TRUE};
use jni::JNIEnv;
use serde::Deserialize;

use backend::default_backend;
use error::OellError;
use inference::MAX_NEW_CAP;
use model::{ChatOutcome, ModelContext};
use template::{Message, Role};

// ───────────────────────────── registre de handles ─────────────────────────────

static REGISTRY: OnceLock<Mutex<HashMap<i64, Arc<ModelContext>>>> = OnceLock::new();
static NEXT_HANDLE: AtomicI64 = AtomicI64::new(1);

fn registry() -> MutexGuard<'static, HashMap<i64, Arc<ModelContext>>> {
    REGISTRY.get_or_init(|| Mutex::new(HashMap::new())).lock().unwrap_or_else(|p| p.into_inner())
}

pub fn register(ctx: ModelContext) -> i64 {
    let handle = NEXT_HANDLE.fetch_add(1, Ordering::Relaxed);
    registry().insert(handle, Arc::new(ctx));
    handle
}

pub fn lookup(handle: i64) -> Result<Arc<ModelContext>, OellError> {
    registry().get(&handle).cloned().ok_or(OellError::InvalidHandle)
}

/// Idempotent. Les poids sont libérés quand le dernier appel en cours se termine (le `Arc`
/// garde le moteur en vie pendant une génération) — jamais en plein milieu.
pub fn unregister(handle: i64) -> bool {
    let removed = registry().remove(&handle); // le verrou est relâché avant le `drop` (potentiellement long)
    removed.is_some()
}

// ───────────────────────────── utilitaires JNI ─────────────────────────────

fn init_logging() {
    #[cfg(target_os = "android")]
    android_logger::init_once(
        android_logger::Config::default().with_tag("oell").with_max_level(log::LevelFilter::Info),
    );
}

/// Prend possession du descripteur transmis par `ParcelFileDescriptor.detachFd()`.
fn take_fd(raw: i32) -> Result<OwnedFd, OellError> {
    if raw < 0 {
        return Err(OellError::InvalidArgument("descripteur de fichier négatif".into()));
    }
    // SAFETY: fcntl(F_GETFD) ne fait que vérifier que le descripteur est ouvert.
    if unsafe { libc::fcntl(raw, libc::F_GETFD) } == -1 {
        return Err(OellError::InvalidArgument("descripteur de fichier invalide".into()));
    }
    // SAFETY: Kotlin a appelé `detachFd()` : le code natif est l'unique propriétaire du fd.
    Ok(unsafe { OwnedFd::from_raw_fd(raw) })
}

fn read_jstring(env: &mut JNIEnv, s: &JString) -> Result<String, OellError> {
    env.get_string(s).map(String::from).map_err(|e| OellError::InvalidArgument(format!("chaîne Java illisible : {e}")))
}

fn to_jstring(env: &mut JNIEnv, s: &str) -> Result<jstring, OellError> {
    env.new_string(s)
        .map(|j| j.into_raw())
        .map_err(|e| OellError::Backend(format!("création de la chaîne Java impossible : {e}")))
}

fn throw(env: &mut JNIEnv, class: &str, msg: &str) {
    if env.exception_check().unwrap_or(false) {
        return; // une exception est déjà en attente
    }
    if env.throw_new(class, msg).is_err() {
        log::error!("[oell_core] impossible de lever {class} : {msg}");
    }
}

/// Exécute `body` sans jamais laisser une panique ou une erreur franchir la frontière JNI.
fn guarded<T>(env: &mut JNIEnv, default: T, body: impl FnOnce(&mut JNIEnv) -> Result<T, OellError>) -> T {
    match catch_unwind(AssertUnwindSafe(|| body(env))) {
        Ok(Ok(v)) => v,
        Ok(Err(e)) => {
            log::error!("[oell_core] {e}");
            throw(env, e.java_class(), &e.to_string());
            default
        }
        Err(_) => {
            log::error!("[oell_core] panique interceptée");
            throw(env, "java/lang/IllegalStateException", "panique interne dans oell_core");
            default
        }
    }
}

pub fn clamp_max_tokens(v: jint) -> u32 {
    if v <= 0 {
        0 // 0 = valeur par défaut du moteur
    } else {
        (v as u32).min(MAX_NEW_CAP)
    }
}

#[derive(Deserialize)]
struct WireMessage {
    role: String,
    content: String,
}

const MAX_MESSAGES: usize = 256;
/// Historique et journal des conversations passées (1 000 000 de caractères) compris.
const MAX_JSON_BYTES: usize = 8 << 20;

/// Rôle sous lequel Kotlin joint le journal des conversations précédentes (ce n'est pas un tour de parole).
const MEMORY_ROLE: &str = "memory";

/// Résumé des échanges sortis de la fenêtre, joint de la même façon.
const SUMMARY_ROLE: &str = "summary";

/// Ce que Kotlin envoie : la conversation et ses deux annexes.
#[derive(Debug, Default)]
pub struct Request {
    pub messages: Vec<Message>,
    pub memory: String,
    pub summary: String,
}

/// `[{"role":"system|user|assistant|memory|summary","content":"…"}, …]`, lu **une seule fois** (jusqu'à 8 Mo).
pub fn parse_request(json: &str) -> Result<Request, OellError> {
    if json.len() > MAX_JSON_BYTES {
        return Err(OellError::InvalidArgument("historique trop volumineux (> 8 Mo)".into()));
    }
    let wire: Vec<WireMessage> = serde_json::from_str(json)
        .map_err(|e| OellError::InvalidArgument(format!("JSON des messages invalide : {e}")))?;
    let count_error = || OellError::InvalidArgument(format!("1 à {MAX_MESSAGES} messages attendus"));
    if wire.len() > MAX_MESSAGES {
        return Err(count_error());
    }
    let mut request = Request::default();
    for w in wire {
        match w.role.as_str() {
            MEMORY_ROLE => request.memory.push_str(&w.content),
            SUMMARY_ROLE => request.summary.push_str(&w.content),
            other => {
                let role =
                    Role::parse(other).ok_or_else(|| OellError::InvalidArgument(format!("rôle inconnu : {other}")))?;
                request.messages.push(Message { role, content: w.content });
            }
        }
    }
    if request.messages.is_empty() {
        return Err(count_error());
    }
    Ok(request)
}

pub fn parse_messages(json: &str) -> Result<Vec<Message>, OellError> {
    parse_request(json).map(|r| r.messages)
}

/// Copie l'image reçue de Kotlin ; la taille est vérifiée AVANT la copie (pas d'allocation démesurée).
fn read_image(env: &mut JNIEnv, array: &JByteArray) -> Result<Vec<u8>, OellError> {
    let unreadable = |e| OellError::InvalidArgument(format!("tableau d'octets illisible : {e}"));
    let len = env.get_array_length(array).map_err(unreadable)?;
    if len < 0 || len as usize > vision::MAX_IMAGE_BYTES {
        return Err(OellError::InvalidArgument(format!("image de {len} octets refusée")));
    }
    env.convert_byte_array(array).map_err(unreadable)
}

// ───────────────────────────── points d'entrée JNI ─────────────────────────────
// Classe Kotlin : com.oell.engine.GGUFEngine (méthodes `external` d'instance → `JObject`).

#[no_mangle]
pub extern "system" fn Java_com_oell_engine_GGUFEngine_nativeInitEngine(
    mut env: JNIEnv,
    _this: JObject,
    fd_model: jint,
    context_size: jint,
    threads: jint,
) -> jlong {
    let fd = take_fd(fd_model); // en premier : le fd est fermé sur tous les chemins d'erreur
    guarded(&mut env, 0, |_| {
        init_logging();
        let fd = fd?;
        let ctx = u32::try_from(context_size).map_err(|_| OellError::InvalidArgument("context_size négatif".into()))?;
        let thr = u32::try_from(threads).map_err(|_| OellError::InvalidArgument("threads négatif".into()))?;
        Ok(register(ModelContext::load(default_backend(), fd, ctx, thr)?))
    })
}

#[no_mangle]
pub extern "system" fn Java_com_oell_engine_GGUFEngine_nativeInitVision(
    mut env: JNIEnv,
    _this: JObject,
    handle: jlong,
    fd_mmproj: jint,
) -> jboolean {
    let fd = take_fd(fd_mmproj);
    guarded(&mut env, JNI_FALSE, |_| {
        let fd = fd?;
        lookup(handle)?.attach_vision(fd)?;
        Ok(JNI_TRUE)
    })
}

#[no_mangle]
pub extern "system" fn Java_com_oell_engine_GGUFEngine_nativeGenerateText(
    mut env: JNIEnv,
    _this: JObject,
    handle: jlong,
    prompt: JString,
    system_prompt: JString,
    max_tokens: jint,
) -> jstring {
    guarded(&mut env, ptr::null_mut(), |env| {
        let ctx = lookup(handle)?;
        let user = read_jstring(env, &prompt)?;
        let system = read_jstring(env, &system_prompt)?;
        let mut msgs = Vec::with_capacity(2);
        if !system.trim().is_empty() {
            msgs.push(Message { role: Role::System, content: system });
        }
        msgs.push(Message { role: Role::User, content: user });
        let text = ctx.chat(msgs, Vec::new(), clamp_max_tokens(max_tokens))?;
        to_jstring(env, &text)
    })
}

#[no_mangle]
pub extern "system" fn Java_com_oell_engine_GGUFEngine_nativeGenerateChat(
    mut env: JNIEnv,
    _this: JObject,
    handle: jlong,
    messages_json: JString,
    max_tokens: jint,
) -> jstring {
    guarded(&mut env, ptr::null_mut(), |env| {
        let ctx = lookup(handle)?;
        let msgs = parse_messages(&read_jstring(env, &messages_json)?)?;
        let text = ctx.chat(msgs, Vec::new(), clamp_max_tokens(max_tokens))?;
        to_jstring(env, &text)
    })
}

/// Remet un morceau de texte à `listener.onToken(String): Boolean` (faux = interrompre). Une exception côté Kotlin
/// interrompt aussi la génération.
fn send_piece(env: &mut JNIEnv, listener: &JObject, piece: &str) -> bool {
    let Ok(text) = env.new_string(piece) else { return false };
    let keep = env
        .call_method(listener, "onToken", "(Ljava/lang/String;)Z", &[JValue::Object(&text)])
        .and_then(|value| value.z())
        .unwrap_or(false);
    let failed = env.exception_check().unwrap_or(true);
    if failed {
        let _ = env.exception_clear();
    }
    // Évite d'accumuler des références locales pendant une longue génération.
    let _ = env.delete_local_ref(text);
    keep && !failed
}

/// Issue d'une génération, en JSON : texte final, raison d'arrêt et mesures.
fn outcome_json(outcome: &ChatOutcome) -> String {
    serde_json::json!({
        "text": outcome.text,
        "stop": format!("{:?}", outcome.stop),
        "promptTokens": outcome.prompt_tokens,
        "generatedTokens": outcome.generated_tokens,
        "seconds": outcome.seconds,
        "pausedSeconds": outcome.paused_seconds,
        "tokPerS": outcome.tok_per_s,
        "loop": outcome.loop_detected,
        "tier": outcome.thermal_tier,
        "first": outcome.first_token_seconds,
        "forgotten": outcome.forgotten,
    })
    .to_string()
}

/// Génération en flux : chaque morceau de texte est remis à `listener` dès qu'il est produit ; rend l'issue en JSON.
#[no_mangle]
pub extern "system" fn Java_com_oell_engine_GGUFEngine_nativeGenerateChatStream(
    mut env: JNIEnv,
    _this: JObject,
    handle: jlong,
    messages_json: JString,
    max_tokens: jint,
    image_bytes: JByteArray,
    image_tokens: jint,
    listener: JObject,
) -> jstring {
    guarded(&mut env, ptr::null_mut(), |env| {
        let ctx = lookup(handle)?;
        let json = read_jstring(env, &messages_json)?;
        let Request { messages, memory, summary } = parse_request(&json)?;
        let images = if image_bytes.is_null() {
            Vec::new()
        } else {
            ctx.set_image_tokens(u32::try_from(image_tokens).unwrap_or(0));
            vec![read_image(env, &image_bytes)?]
        };
        let outcome = ctx.chat_stream_with_memory(
            messages,
            &memory,
            &summary,
            images,
            clamp_max_tokens(max_tokens),
            &mut |piece| send_piece(env, &listener, piece),
        )?;
        to_jstring(env, &outcome_json(&outcome))
    })
}

/// Demande du système (`onTrimMemory`) : libère le projecteur de vision s'il est résident et si aucune génération n'est en cours.
#[no_mangle]
pub extern "system" fn Java_com_oell_engine_GGUFEngine_nativeUnloadVision(
    _env: JNIEnv,
    _this: JObject,
    handle: jlong,
) -> jboolean {
    match lookup(handle) {
        Ok(ctx) if ctx.trim_memory() => JNI_TRUE,
        _ => JNI_FALSE,
    }
}

/// Mesure thermique d'Android (statut, marge prévisionnelle) : la génération en cours s'y adapte.
#[no_mangle]
pub extern "system" fn Java_com_oell_engine_GGUFEngine_nativeSetThermal(
    _env: JNIEnv,
    _this: JObject,
    handle: jlong,
    status: jint,
    headroom: jfloat,
) {
    if let Ok(ctx) = lookup(handle) {
        ctx.set_thermal(status, headroom);
    }
}

#[no_mangle]
pub extern "system" fn Java_com_oell_engine_GGUFEngine_nativeAnalyzeImage(
    mut env: JNIEnv,
    _this: JObject,
    handle: jlong,
    image_bytes: JByteArray,
    prompt: JString,
) -> jstring {
    guarded(&mut env, ptr::null_mut(), |env| {
        let ctx = lookup(handle)?;
        let user = read_jstring(env, &prompt)?;
        let bytes = read_image(env, &image_bytes)?;
        let msgs = vec![Message { role: Role::User, content: user }];
        let text = ctx.chat(msgs, vec![bytes], 0)?;
        to_jstring(env, &text)
    })
}

/// Silencieux si le handle est inconnu (annulation tardive après fermeture).
#[no_mangle]
pub extern "system" fn Java_com_oell_engine_GGUFEngine_nativeCancel(_env: JNIEnv, _this: JObject, handle: jlong) {
    if let Ok(ctx) = lookup(handle) {
        ctx.cancel();
    }
}

/// Idempotent : libérer deux fois ne fait rien.
#[no_mangle]
pub extern "system" fn Java_com_oell_engine_GGUFEngine_nativeFreeEngine(_env: JNIEnv, _this: JObject, handle: jlong) {
    unregister(handle);
}

// ───────────────────────────── OCR : prétraitement des photos de documents ─────────────────────────────
// Classe Kotlin : com.oell.engine.OcrPrep (méthode `external` statique → `JClass`).

/// Corrige l'éclairage et redresse le texte d'une photo en niveaux de gris (`width × height` octets, ligne par ligne).
/// Le résultat est écrit dans `dst` (même taille) ; renvoie l'inclinaison corrigée, en degrés.
/// Schéma d'un bloc « circuit » : dessin, contrôles et SVG en JSON (`com.oell.engine.CircuitDraw`).
#[no_mangle]
pub extern "system" fn Java_com_oell_engine_CircuitDraw_nativeRender(
    mut env: JNIEnv,
    _class: JClass,
    text: JString,
) -> jstring {
    guarded(&mut env, std::ptr::null_mut(), |env| {
        let text = read_jstring(env, &text)?;
        to_jstring(env, &circuit::render(&text)?)
    })
}

#[no_mangle]
pub extern "system" fn Java_com_oell_engine_OcrPrep_nativePrepare(
    mut env: JNIEnv,
    _class: JClass,
    src: JByteArray,
    width: jint,
    height: jint,
    dst: JByteArray,
) -> jfloat {
    guarded(&mut env, 0.0, |env| {
        let (w, h) = ocrprep::check_dims(width, height)?; // taille vérifiée AVANT toute copie
        let expected = w * h;
        for (name, array) in [("source", &src), ("destination", &dst)] {
            let len = env
                .get_array_length(array)
                .map_err(|e| OellError::InvalidArgument(format!("tableau {name} illisible : {e}")))?;
            if usize::try_from(len).ok() != Some(expected) {
                return Err(OellError::InvalidArgument(format!("tableau {name} de {len} octets pour {w}×{h} px")));
            }
        }
        let gray = env
            .convert_byte_array(&src)
            .map_err(|e| OellError::InvalidArgument(format!("tableau source illisible : {e}")))?;
        let prepared = ocrprep::prepare(&gray, w, h)?;
        let out: Vec<i8> = prepared.pixels.iter().map(|&b| b as i8).collect();
        env.set_byte_array_region(&dst, 0, &out)
            .map_err(|e| OellError::InvalidArgument(format!("tableau destination non écrit : {e}")))?;
        Ok(prepared.angle_deg)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::mock::MockBackend;
    use crate::testutil::{gguf_fd, rich_device, shared_probe};
    use std::os::fd::IntoRawFd;

    fn new_ctx() -> ModelContext {
        let (backend, _) = MockBackend::new();
        let (probe, _) = shared_probe(rich_device());
        ModelContext::load_with(Box::new(backend), gguf_fd(), 0, 0, probe).unwrap()
    }

    #[test]
    fn handle_lifecycle_is_safe() {
        let h = register(new_ctx());
        let h2 = register(new_ctx());
        assert!(h > 0 && h2 > 0 && h != h2);
        assert!(lookup(h).is_ok());
        assert!(unregister(h));
        assert!(matches!(lookup(h), Err(OellError::InvalidHandle)), "handle périmé");
        assert!(!unregister(h), "double libération sans effet");
        assert!(matches!(lookup(0), Err(OellError::InvalidHandle)));
        assert!(matches!(lookup(-7), Err(OellError::InvalidHandle)));
        assert!(unregister(h2));
    }

    #[test]
    fn in_flight_engine_survives_unregister() {
        let h = register(new_ctx());
        let ctx = lookup(h).unwrap(); // appel « en cours »
        unregister(h);
        let out = ctx.chat(vec![Message { role: Role::User, content: "salut".into() }], vec![], 16).unwrap();
        assert_eq!(out, "Bonjour !");
    }

    #[test]
    fn take_fd_validates_descriptors() {
        assert!(take_fd(-1).is_err());
        assert!(take_fd(1_000_000).is_err());
        let raw = std::fs::File::open("/dev/null").unwrap().into_raw_fd();
        assert!(take_fd(raw).is_ok()); // l'OwnedFd retourné est aussitôt fermé
        assert!(take_fd(raw).is_err(), "déjà fermé : détecté");
    }

    #[test]
    fn max_tokens_is_clamped() {
        assert_eq!(clamp_max_tokens(-5), 0);
        assert_eq!(clamp_max_tokens(0), 0);
        assert_eq!(clamp_max_tokens(512), 512);
        assert_eq!(clamp_max_tokens(i32::MAX), MAX_NEW_CAP);
    }

    #[test]
    fn messages_json_is_parsed_and_checked() {
        let ok = parse_messages(
            r#"[{"role":"system","content":"s"},{"role":"user","content":"u"},{"role":"model","content":"a"}]"#,
        )
        .unwrap();
        assert_eq!(ok.len(), 3);
        assert_eq!(ok[2].role, Role::Assistant);
        let with = r#"[{"role":"user","content":"u"},{"role":"memory","content":"m"}]"#;
        assert_eq!((parse_messages(with).unwrap().len(), parse_request(with).unwrap().memory), (1, "m".to_string()));
        assert!(parse_messages("[]").is_err());
        assert!(parse_messages("pas du json").is_err());
        assert!(parse_messages(r#"[{"role":"root","content":"x"}]"#).is_err());
        assert!(parse_messages(r#"[{"role":"user"}]"#).is_err());
        let too_many = format!("[{}]", vec![r#"{"role":"user","content":"x"}"#; MAX_MESSAGES + 1].join(","));
        assert!(parse_messages(&too_many).is_err());
    }

    #[test]
    fn outcome_json_carries_text_stop_and_measures() {
        let outcome = ChatOutcome {
            text: "Bonjour".into(),
            stop: crate::inference::StopReason::MaxTokens,
            prompt_tokens: 12,
            generated_tokens: 3,
            seconds: 2.5,
            paused_seconds: 0.5,
            tok_per_s: 1.5,
            loop_detected: false,
            thermal_tier: 2,
            first_token_seconds: 0.5,
            forgotten: 0,
        };
        let v: serde_json::Value = serde_json::from_str(&outcome_json(&outcome)).unwrap();
        assert_eq!(v["text"], "Bonjour");
        assert_eq!(v["stop"], "MaxTokens");
        assert_eq!(v["promptTokens"], 12);
        assert_eq!(v["generatedTokens"], 3);
        assert_eq!(v["loop"], false);
    }
}
