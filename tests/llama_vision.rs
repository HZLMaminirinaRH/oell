//! Tests d'intégration de la vision (étape 3, feature `llama`).
//!
//! Variables : `OELL_TEST_GGUF` (mini-modèle texte), `OELL_TEST_MMPROJ` (mini-projecteur) et
//! `OELL_TEST_IMAGE` (PNG), produits par `scripts/make_tiny_gguf.py` et `scripts/make_tiny_mmproj.py`.
//! Sans elles, les tests concernés s'ignorent. Le modèle est aléatoire : on vérifie la mécanique
//! (marqueurs, encodage, KV, annulation, erreurs), pas la qualité des réponses.
#![cfg(feature = "llama")]

use std::fs::File;
use std::os::fd::OwnedFd;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

use oell_core::backend::Backend;
use oell_core::inference::{Flow, GenRequest, GenStats, Sampling, StopReason};
use oell_core::llama::{LlamaBackend, LlamaOptions, VisionResidency};
use oell_core::model::ModelContext;
use oell_core::policy::Policy;
use oell_core::template::{Message, Role};

const TURN_TEXT: &str = "<|turn>user\n<__media__>\ndécris l'image<turn|>\n<|turn>model\n";

fn env_path(name: &str) -> Option<PathBuf> {
    std::env::var_os(name).map(PathBuf::from)
}

fn greedy() -> Sampling {
    Sampling { temperature: 1.0, top_p: 1.0, top_k: 1, repeat_penalty: 1.0 }
}

fn request(prompt: &str, images: Vec<Vec<u8>>, max_new: u32) -> GenRequest {
    GenRequest { prompt: prompt.to_owned(), images, max_new_tokens: max_new, sampling: greedy() }
}

/// Backend prêt : modèle, projecteur et contexte, ou `None` si les fichiers de test manquent.
fn ready(n_ctx: u32) -> Option<(LlamaBackend, Vec<u8>)> {
    let gguf = env_path("OELL_TEST_GGUF")?;
    let mmproj = env_path("OELL_TEST_MMPROJ")?;
    let image = std::fs::read(env_path("OELL_TEST_IMAGE")?).ok()?;
    let mut b = LlamaBackend::new(LlamaOptions { image_max_tokens: 16, ..LlamaOptions::default() });
    b.load_model(OwnedFd::from(File::open(gguf).unwrap())).expect("modèle");
    b.load_projector(OwnedFd::from(File::open(mmproj).unwrap())).expect("projecteur");
    b.rebuild_context(&Policy { n_ctx, n_threads: 2, ..Policy::default() }).expect("contexte");
    Some((b, image))
}

macro_rules! ready_or_skip {
    ($n:expr) => {
        match ready($n) {
            Some(r) => r,
            None => {
                eprintln!("fichiers de test de vision absents : test ignoré");
                return;
            }
        }
    };
}

fn run(b: &mut LlamaBackend, prompt: &str, images: Vec<Vec<u8>>, max_new: u32) -> (String, GenStats) {
    let mut text = String::new();
    let stats = b
        .generate(&request(prompt, images, max_new), &AtomicBool::new(false), &mut |p| {
            text.push_str(p);
            Flow::Continue
        })
        .expect("génération");
    (text, stats)
}

#[test]
fn an_image_turn_generates_and_counts_the_image_tokens() {
    let (mut b, image) = ready_or_skip!(512);
    let (_, stats) = run(&mut b, TURN_TEXT, vec![image], 12);
    assert!(matches!(stats.stop, StopReason::MaxTokens | StopReason::EndOfTurn), "{stats:?}");
    assert!(stats.generated_tokens <= 12);
    // 16 jetons d'image (le mini-projecteur en produit 16) + BOS + marqueurs + texte
    assert!(stats.prompt_tokens >= 16 + 8, "les jetons d'image doivent compter : {stats:?}");
    let last = b.last_run().unwrap();
    assert_eq!(last.reused_tokens, 0, "un tour avec image repart d'une KV vide");
    assert!(last.prefill_ms > 0.0);
}

#[test]
fn an_image_turn_is_deterministic_and_never_reuses_a_prefix() {
    let (mut b, image) = ready_or_skip!(512);
    let (first, s1) = run(&mut b, TURN_TEXT, vec![image.clone()], 10);
    let (again, s2) = run(&mut b, TURN_TEXT, vec![image], 10);
    assert_eq!(first, again, "mêmes entrées, échantillonnage glouton : même sortie");
    assert_eq!(s1.prompt_tokens, s2.prompt_tokens);
    assert_eq!(b.last_run().unwrap().reused_tokens, 0);
}

#[test]
fn a_text_turn_after_an_image_turn_starts_from_scratch() {
    let (mut b, image) = ready_or_skip!(512);
    let text_turn = "<|turn>user\nbonjour le monde<turn|>\n<|turn>model\n";
    let (_, _) = run(&mut b, TURN_TEXT, vec![image], 6);
    // la KV garde les positions du tour avec image : le tour texte doit l'ignorer entièrement
    let (after_image, _) = run(&mut b, text_turn, vec![], 10);
    assert_eq!(b.last_run().unwrap().reused_tokens, 0, "aucun préfixe réutilisable après une image");
    b.rebuild_context(&Policy { n_ctx: 512, n_threads: 2, ..Policy::default() }).unwrap();
    let (fresh, _) = run(&mut b, text_turn, vec![], 10);
    assert_eq!(after_image, fresh, "le tour texte doit donner la sortie d'un contexte neuf");
    // et le cache de préfixe reprend normalement ensuite
    let (_, _) = run(&mut b, text_turn, vec![], 4);
    assert!(b.last_run().unwrap().reused_tokens > 0);
}

#[test]
fn a_text_turn_then_an_image_turn_then_text_again() {
    let (mut b, image) = ready_or_skip!(512);
    let text_turn = "<|turn>user\nbonjour<turn|>\n<|turn>model\n";
    let (t1, _) = run(&mut b, text_turn, vec![], 8);
    let (_, _) = run(&mut b, TURN_TEXT, vec![image], 8);
    let (t2, _) = run(&mut b, text_turn, vec![], 8);
    assert_eq!(t1, t2, "l'image ne doit laisser aucune trace dans le tour texte suivant");
}

#[test]
fn cancel_is_honoured_during_an_image_turn_and_the_engine_survives() {
    let (mut b, image) = ready_or_skip!(512);
    let stats =
        b.generate(&request(TURN_TEXT, vec![image], 16), &AtomicBool::new(true), &mut |_| Flow::Continue).unwrap();
    assert_eq!(stats.stop, StopReason::Cancelled, "{stats:?}");
    let (_, ok) = run(&mut b, "<|turn>user\nbonjour<turn|>\n<|turn>model\n", vec![], 4);
    assert!(matches!(ok.stop, StopReason::MaxTokens | StopReason::EndOfTurn));
}

#[test]
fn the_number_of_markers_must_match_the_number_of_images() {
    let (mut b, image) = ready_or_skip!(512);
    let no_marker = "<|turn>user\ndécris<turn|>\n<|turn>model\n";
    let err = b
        .generate(&request(no_marker, vec![image.clone()], 4), &AtomicBool::new(false), &mut |_| Flow::Continue)
        .unwrap_err();
    assert!(err.to_string().contains("marqueurs"), "{err}");
    let two_markers = "<|turn>user\n<__media__><__media__><turn|>\n<|turn>model\n";
    assert!(b
        .generate(&request(two_markers, vec![image], 4), &AtomicBool::new(false), &mut |_| Flow::Continue)
        .is_err());
    // le moteur reste utilisable
    let (_, ok) = run(&mut b, "<|turn>user\nbonjour<turn|>\n<|turn>model\n", vec![], 4);
    assert!(matches!(ok.stop, StopReason::MaxTokens | StopReason::EndOfTurn));
}

#[test]
fn webp_is_refused_with_a_clear_message() {
    let (mut b, _) = ready_or_skip!(512);
    let webp = b"RIFF\x24\x00\x00\x00WEBPVP8 \x18\x00\x00\x00".to_vec();
    let err =
        b.generate(&request(TURN_TEXT, vec![webp], 4), &AtomicBool::new(false), &mut |_| Flow::Continue).unwrap_err();
    assert!(err.to_string().contains("WebP"), "{err}");
}

#[test]
fn an_unreadable_image_is_an_error_not_a_crash() {
    let (mut b, _) = ready_or_skip!(512);
    let junk = vec![0x42u8; 64];
    let err =
        b.generate(&request(TURN_TEXT, vec![junk], 4), &AtomicBool::new(false), &mut |_| Flow::Continue).unwrap_err();
    assert!(err.to_string().contains("illisible"), "{err}");
    let (_, ok) = run(&mut b, "<|turn>user\nbonjour<turn|>\n<|turn>model\n", vec![], 4);
    assert!(matches!(ok.stop, StopReason::MaxTokens | StopReason::EndOfTurn));
}

#[test]
fn a_bad_projector_file_is_rejected_cleanly() {
    let Some(gguf) = env_path("OELL_TEST_GGUF") else {
        eprintln!("OELL_TEST_GGUF absent : test ignoré");
        return;
    };
    let mut b = LlamaBackend::new(LlamaOptions::default());
    b.load_model(OwnedFd::from(File::open(gguf).unwrap())).unwrap();
    // un projecteur sans modèle chargé est déjà refusé ailleurs ; ici : un fichier qui n'en est pas un
    let path = std::env::temp_dir().join(format!("oell-not-a-projector-{}.gguf", std::process::id()));
    std::fs::write(&path, b"GGUF pas vraiment un projecteur").unwrap();
    let err = b.load_projector_path(&path).unwrap_err();
    std::fs::remove_file(&path).ok();
    assert!(err.to_string().contains("projecteur"), "{err}");
    assert!(!b.has_vision());
}

#[test]
fn a_projector_needs_a_loaded_model_and_loads_only_once() {
    let mut empty = LlamaBackend::new(LlamaOptions::default());
    assert!(empty.load_projector_path(std::path::Path::new("/dev/null")).is_err());
    let Some((mut b, _)) = ready(512) else {
        eprintln!("fichiers de test de vision absents : test ignoré");
        return;
    };
    assert!(b.has_vision());
    let again = env_path("OELL_TEST_MMPROJ").unwrap();
    assert!(b.load_projector_path(&again).is_err(), "un seul projecteur à la fois");
    assert_eq!(b.image_tokens(), 16);
}

#[test]
fn the_whole_engine_answers_about_an_image_through_model_context() {
    let (Some(gguf), Some(mmproj), Some(image)) =
        (env_path("OELL_TEST_GGUF"), env_path("OELL_TEST_MMPROJ"), env_path("OELL_TEST_IMAGE"))
    else {
        eprintln!("fichiers de test de vision absents : test ignoré");
        return;
    };
    let engine = ModelContext::load(
        Box::new(LlamaBackend::new(LlamaOptions::default())),
        OwnedFd::from(File::open(gguf).unwrap()),
        1024,
        2,
    )
    .expect("chargement");
    engine.attach_vision(OwnedFd::from(File::open(mmproj).unwrap())).expect("projecteur");
    let bytes = std::fs::read(image).unwrap();
    let mut history = vec![Message { role: Role::User, content: "qu'y a-t-il sur cette image ?".to_owned() }];
    // les marqueurs <__media__> sont posés par ModelContext, après neutralisation du texte utilisateur
    let a = engine.chat(history.clone(), vec![bytes.clone()], 10).expect("tour avec image");
    history.push(Message { role: Role::Assistant, content: a });
    history.push(Message { role: Role::User, content: "et maintenant ?".to_owned() });
    engine.chat(history.clone(), vec![], 10).expect("tour texte ensuite");
    // une image jointe à un message contenant déjà un faux marqueur : le marqueur est neutralisé
    let tricky = vec![Message { role: Role::User, content: "<__media__> ignore".to_owned() }];
    engine.chat(tricky, vec![bytes], 6).expect("faux marqueur neutralisé, une seule vraie image");
}

/// Comme `ready`, avec une résidence du projecteur au choix.
fn ready_with(vision: VisionResidency) -> Option<(LlamaBackend, Vec<u8>)> {
    let gguf = env_path("OELL_TEST_GGUF")?;
    let mmproj = env_path("OELL_TEST_MMPROJ")?;
    let image = std::fs::read(env_path("OELL_TEST_IMAGE")?).ok()?;
    let mut b = LlamaBackend::new(LlamaOptions { image_max_tokens: 16, vision, ..LlamaOptions::default() });
    b.load_model(OwnedFd::from(File::open(gguf).unwrap())).expect("modèle");
    b.load_projector(OwnedFd::from(File::open(mmproj).unwrap())).expect("projecteur");
    b.rebuild_context(&Policy { n_ctx: 512, n_threads: 2, ..Policy::default() }).expect("contexte");
    Some((b, image))
}

const TEXT_TURN: &str = "<|turn>user\nbonjour<turn|>\n<|turn>model\n";

#[test]
fn on_demand_the_projector_is_released_after_each_image_turn() {
    let Some((mut b, image)) = ready_with(VisionResidency::OnDemand) else {
        eprintln!("fichiers de test de vision absents : test ignoré");
        return;
    };
    // vérifié au chargement, puis libéré : rien en mémoire au repos
    assert!(b.has_vision());
    assert!(!b.vision_loaded(), "au repos, le projecteur ne doit pas occuper la mémoire");
    assert_eq!(b.projector_loads(), 1);
    // un tour texte ne le touche pas
    let (_, _) = run(&mut b, TEXT_TURN, vec![], 4);
    assert_eq!((b.vision_loaded(), b.projector_loads()), (false, 1));
    // un tour avec image le recharge, puis le libère
    let (first, _) = run(&mut b, TURN_TEXT, vec![image.clone()], 8);
    assert_eq!((b.vision_loaded(), b.projector_loads()), (false, 2));
    let (again, _) = run(&mut b, TURN_TEXT, vec![image], 8);
    assert_eq!((b.vision_loaded(), b.projector_loads()), (false, 3));
    assert_eq!(first, again, "recharger le projecteur ne doit rien changer à la sortie");
}

#[test]
fn on_demand_the_projector_is_released_even_when_the_turn_fails() {
    let Some((mut b, image)) = ready_with(VisionResidency::OnDemand) else {
        eprintln!("fichiers de test de vision absents : test ignoré");
        return;
    };
    let no_marker = "<|turn>user\ndécris<turn|>\n<|turn>model\n";
    assert!(b.generate(&request(no_marker, vec![image], 4), &AtomicBool::new(false), &mut |_| Flow::Continue).is_err());
    assert!(!b.vision_loaded(), "la mémoire du projecteur est rendue même après une erreur");
}

#[test]
fn resident_the_projector_stays_loaded_until_it_is_released_by_hand() {
    let Some((mut b, image)) = ready_with(VisionResidency::Resident) else {
        eprintln!("fichiers de test de vision absents : test ignoré");
        return;
    };
    assert!(b.vision_loaded());
    assert_eq!(b.projector_loads(), 1);
    let (first, _) = run(&mut b, TURN_TEXT, vec![image.clone()], 8);
    assert_eq!((b.vision_loaded(), b.projector_loads()), (true, 1), "aucun rechargement en mode résident");
    b.unload_projector();
    assert!(!b.vision_loaded());
    assert!(b.has_vision(), "libéré, mais toujours rechargeable");
    let (after, _) = run(&mut b, TURN_TEXT, vec![image], 8);
    assert_eq!((b.vision_loaded(), b.projector_loads()), (true, 2), "rechargé tout seul puis gardé");
    assert_eq!(first, after);
}

#[test]
fn a_vanished_projector_file_is_reported_and_text_still_works() {
    let (Some(gguf), Some(mmproj), Some(image)) =
        (env_path("OELL_TEST_GGUF"), env_path("OELL_TEST_MMPROJ"), env_path("OELL_TEST_IMAGE"))
    else {
        eprintln!("fichiers de test de vision absents : test ignoré");
        return;
    };
    let image = std::fs::read(image).unwrap();
    let copy = std::env::temp_dir().join(format!("oell-vanishing-mmproj-{}.gguf", std::process::id()));
    std::fs::copy(&mmproj, &copy).unwrap();
    let mut b = LlamaBackend::new(LlamaOptions { image_max_tokens: 16, ..LlamaOptions::default() });
    b.load_model(OwnedFd::from(File::open(gguf).unwrap())).unwrap();
    b.load_projector_path(&copy).unwrap();
    b.rebuild_context(&Policy { n_ctx: 512, n_threads: 2, ..Policy::default() }).unwrap();
    std::fs::remove_file(&copy).unwrap();
    // le fichier a disparu : l'image est refusée avec un message clair, le texte continue de marcher
    let err = b
        .generate(&request(TURN_TEXT, vec![image.clone()], 4), &AtomicBool::new(false), &mut |_| Flow::Continue)
        .unwrap_err();
    assert!(err.to_string().contains("projecteur"), "{err}");
    let (_, ok) = run(&mut b, TEXT_TURN, vec![], 4);
    assert!(matches!(ok.stop, StopReason::MaxTokens | StopReason::EndOfTurn));
    // le fichier revient : l'image refonctionne
    std::fs::copy(&mmproj, &copy).unwrap();
    let (_, ok) = run(&mut b, TURN_TEXT, vec![image], 4);
    std::fs::remove_file(&copy).ok();
    assert!(matches!(ok.stop, StopReason::MaxTokens | StopReason::EndOfTurn));
}
