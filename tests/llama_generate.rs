//! Tests d'intégration du backend llama.cpp (étape 2b, feature `llama`).
//!
//! Ils lisent `OELL_TEST_GGUF=/chemin/mini.gguf` (voir `scripts/make_tiny_gguf.py`) et s'ignorent
//! sinon. Le modèle est aléatoire : on vérifie la mécanique (flux, annulation, cache, reconstruction
//! du contexte), pas la qualité des réponses. L'échantillonnage est glouton (`top_k = 1`) pour que
//! les comparaisons soient déterministes.
#![cfg(feature = "llama")]

use std::fs::File;
use std::os::fd::OwnedFd;
use std::sync::atomic::{AtomicBool, Ordering};

use oell_core::backend::{default_backend, Backend};
use oell_core::inference::{Flow, GenRequest, GenStats, Sampling, StopReason};
use oell_core::llama::{LlamaBackend, LlamaOptions};
use oell_core::model::ModelContext;
use oell_core::policy::Policy;
use oell_core::template::{Message, Role};

const TURN_A: &str = "<|turn>user\nbonjour le monde<turn|>\n<|turn>model\n";

fn tiny_fd() -> Option<OwnedFd> {
    let path = std::env::var_os("OELL_TEST_GGUF")?;
    Some(OwnedFd::from(File::open(path).expect("OELL_TEST_GGUF illisible")))
}

fn greedy() -> Sampling {
    Sampling { temperature: 1.0, top_p: 1.0, top_k: 1, repeat_penalty: 1.0 }
}

fn policy(n_ctx: u32, n_threads: u32) -> Policy {
    Policy { n_ctx, n_threads, ..Policy::default() }
}

fn ready(n_ctx: u32) -> Option<LlamaBackend> {
    let fd = tiny_fd()?;
    let mut b = LlamaBackend::new(LlamaOptions::default());
    b.load_model(fd).expect("chargement");
    b.rebuild_context(&policy(n_ctx, 2)).expect("contexte");
    b.warmup().expect("échauffement");
    Some(b)
}

fn request(prompt: &str, max_new: u32) -> GenRequest {
    GenRequest { prompt: prompt.to_owned(), images: vec![], max_new_tokens: max_new, sampling: greedy() }
}

fn run(b: &mut LlamaBackend, prompt: &str, max_new: u32) -> (String, GenStats) {
    let mut text = String::new();
    let stats = b
        .generate(&request(prompt, max_new), &AtomicBool::new(false), &mut |p| {
            text.push_str(p);
            Flow::Continue
        })
        .expect("génération");
    (text, stats)
}

macro_rules! backend_or_skip {
    ($n:expr) => {
        match ready($n) {
            Some(b) => b,
            None => {
                eprintln!("OELL_TEST_GGUF absent : test ignoré");
                return;
            }
        }
    };
}

#[test]
fn generates_a_stream_within_the_budget() {
    let mut b = backend_or_skip!(256);
    let (text, stats) = run(&mut b, TURN_A, 24);
    assert!(stats.prompt_tokens >= 4, "BOS + marqueurs + texte : {stats:?}");
    assert!(stats.generated_tokens <= 24, "{stats:?}");
    assert!(matches!(stats.stop, StopReason::MaxTokens | StopReason::EndOfTurn), "{stats:?}");
    if stats.generated_tokens > 0 {
        assert!(b.last_run().is_some());
    }
    eprintln!("flux : {text:?} ({stats:?})");
}

#[test]
fn greedy_is_deterministic_and_the_prefix_cache_changes_nothing() {
    let mut b = backend_or_skip!(256);
    let (first, s1) = run(&mut b, TURN_A, 16);
    // même prompt : tout le préfixe est réutilisé sauf le dernier jeton (logits frais)
    let (again, s2) = run(&mut b, TURN_A, 16);
    let last = b.last_run().unwrap();
    assert_eq!(last.reused_tokens, s2.prompt_tokens - 1, "préfixe réutilisé");
    assert_eq!(first, again, "le cache de préfixe ne doit rien changer");
    assert_eq!(s1.generated_tokens, s2.generated_tokens);
    // contexte neuf : mêmes jetons
    b.rebuild_context(&policy(256, 2)).unwrap();
    let (fresh, _) = run(&mut b, TURN_A, 16);
    assert_eq!(b.last_run().unwrap().reused_tokens, 0, "contexte neuf : rien à réutiliser");
    assert_eq!(first, fresh);
}

#[test]
fn a_second_turn_only_decodes_the_new_tokens() {
    let mut b = backend_or_skip!(256);
    let (_, a) = run(&mut b, TURN_A, 8);
    let turn_b = format!("{TURN_A}salut<turn|>\n<|turn>model\n");
    let (with_cache, _) = run(&mut b, &turn_b, 8);
    let reused = b.last_run().unwrap().reused_tokens;
    assert!(reused >= a.prompt_tokens, "le tour A ({}) doit être réutilisé, vu {reused}", a.prompt_tokens);
    // même résultat qu'en repartant de zéro
    b.rebuild_context(&policy(256, 2)).unwrap();
    let (fresh, _) = run(&mut b, &turn_b, 8);
    assert_eq!(with_cache, fresh);
}

#[test]
fn cancel_before_the_start_is_honoured() {
    let mut b = backend_or_skip!(256);
    let cancel = AtomicBool::new(true);
    let stats = b.generate(&request(TURN_A, 16), &cancel, &mut |_| Flow::Continue).unwrap();
    assert_eq!(stats.stop, StopReason::Cancelled);
    assert_eq!(stats.generated_tokens, 0);
    // et le moteur reste utilisable ensuite
    let (_, ok) = run(&mut b, TURN_A, 4);
    assert!(matches!(ok.stop, StopReason::MaxTokens | StopReason::EndOfTurn));
}

#[test]
fn cancel_during_generation_stops_the_stream() {
    let mut b = backend_or_skip!(256);
    let cancel = AtomicBool::new(false);
    let mut pieces = 0u32;
    let stats = b
        .generate(&request(TURN_A, 64), &cancel, &mut |_| {
            pieces += 1;
            if pieces == 3 {
                cancel.store(true, Ordering::SeqCst);
            }
            Flow::Continue
        })
        .unwrap();
    if stats.stop == StopReason::EndOfTurn && pieces < 3 {
        eprintln!("le modèle aléatoire a terminé avant 3 morceaux : test sans objet");
        return;
    }
    assert_eq!(stats.stop, StopReason::Cancelled, "{stats:?}");
    assert!(pieces <= 4, "l'annulation doit couper net, vu {pieces} morceaux");
}

#[test]
fn the_stream_callback_can_stop_generation() {
    let mut b = backend_or_skip!(256);
    let mut pieces = 0u32;
    let stats = b
        .generate(&request(TURN_A, 64), &AtomicBool::new(false), &mut |_| {
            pieces += 1;
            Flow::Stop
        })
        .unwrap();
    if stats.generated_tokens == 0 {
        eprintln!("le modèle aléatoire a terminé tout de suite : test sans objet");
        return;
    }
    assert_eq!(stats.stop, StopReason::Guard);
    assert_eq!(pieces, 1);
}

#[test]
fn the_context_can_be_rebuilt_with_another_size_and_thread_count() {
    let mut b = backend_or_skip!(256);
    let (before, _) = run(&mut b, TURN_A, 8);
    b.rebuild_context(&policy(128, 1)).unwrap();
    let (after, _) = run(&mut b, TURN_A, 8);
    assert_eq!(before, after, "les poids sont les mêmes : sortie identique");
    b.rebuild_context(&policy(512, 3)).unwrap();
    let (again, _) = run(&mut b, TURN_A, 8);
    assert_eq!(before, again);
}

#[test]
fn a_prompt_longer_than_the_context_is_an_error_not_a_crash() {
    let mut b = backend_or_skip!(64);
    let long = format!("<|turn>user\n{}<turn|>\n<|turn>model\n", "bonjour le monde ".repeat(40));
    let err = b.generate(&request(&long, 8), &AtomicBool::new(false), &mut |_| Flow::Continue).unwrap_err();
    assert!(err.to_string().contains("prompt trop long"), "{err}");
    // le moteur reste utilisable
    let (_, ok) = run(&mut b, TURN_A, 4);
    assert!(matches!(ok.stop, StopReason::MaxTokens | StopReason::EndOfTurn));
}

#[test]
fn images_are_refused_until_the_vision_step() {
    let mut b = backend_or_skip!(256);
    let mut req = request(TURN_A, 4);
    req.images = vec![vec![0xFF, 0xD8, 0xFF, 0xE0]];
    assert!(b.generate(&req, &AtomicBool::new(false), &mut |_| Flow::Continue).is_err());
}

#[test]
fn a_context_is_required_before_generating() {
    let Some(fd) = tiny_fd() else {
        eprintln!("OELL_TEST_GGUF absent : test ignoré");
        return;
    };
    let mut b = LlamaBackend::new(LlamaOptions::default());
    b.load_model(fd).unwrap();
    assert!(b.generate(&request(TURN_A, 4), &AtomicBool::new(false), &mut |_| Flow::Continue).is_err());
    assert!(b.load_projector(OwnedFd::from(File::open("/dev/null").unwrap())).is_err());
}

#[test]
fn the_whole_engine_chats_through_model_context() {
    let Some(fd) = tiny_fd() else {
        eprintln!("OELL_TEST_GGUF absent : test ignoré");
        return;
    };
    let engine =
        ModelContext::load(Box::new(LlamaBackend::new(LlamaOptions::default())), fd, 1024, 2).expect("chargement");
    let mut history = vec![Message { role: Role::User, content: "bonjour".to_owned() }];
    let a = engine.chat(history.clone(), vec![], 12).expect("premier tour");
    history.push(Message { role: Role::Assistant, content: a });
    history.push(Message { role: Role::User, content: "et toi ?".to_owned() });
    engine.chat(history, vec![], 12).expect("second tour");
    assert!(engine.policy().n_ctx >= 1024);
}

#[test]
fn the_default_backend_is_llama_cpp_when_the_feature_is_on() {
    let Some(fd) = tiny_fd() else {
        eprintln!("OELL_TEST_GGUF absent : test ignoré");
        return;
    };
    // c'est ce backend que la couche JNI instancie : il ne doit plus répondre « non lié »
    let mut b = default_backend();
    b.load_model(fd).expect("le backend par défaut doit charger un GGUF");
    b.rebuild_context(&policy(256, 2)).expect("contexte");
}
