//! Tests d'intégration de l'étape 2a (feature `llama`).
//!
//! Ceux qui ont besoin d'un GGUF lisent `OELL_TEST_GGUF=/chemin/modele.gguf` et s'ignorent sinon
//! (en CI : `python3 scripts/make_tiny_gguf.py tiny.gguf`). Le test du fichier invalide, lui,
//! tourne toujours.
#![cfg(feature = "llama")]

use std::fs::File;
use std::io::Write;
use std::os::fd::OwnedFd;

use oell_core::error::OellError;
use oell_core::llama::{Model, TokenKind};

fn model_from_env() -> Option<Model> {
    let path = std::env::var_os("OELL_TEST_GGUF")?;
    let file = File::open(path).expect("OELL_TEST_GGUF illisible");
    Some(Model::load(OwnedFd::from(file)).expect("chargement du GGUF de test"))
}

#[test]
fn invalid_file_is_rejected_cleanly() {
    let path = std::env::temp_dir().join(format!("oell-not-a-gguf-{}.bin", std::process::id()));
    File::create(&path).unwrap().write_all(b"ceci n'est pas un GGUF, juste du texte").unwrap();
    let file = File::open(&path).unwrap();
    let result = Model::load(OwnedFd::from(file));
    std::fs::remove_file(&path).ok();
    assert!(matches!(result, Err(OellError::Backend(_))), "un fichier invalide doit donner Backend(..)");
}

#[test]
fn empty_file_is_rejected_cleanly() {
    let path = std::env::temp_dir().join(format!("oell-empty-{}.bin", std::process::id()));
    File::create(&path).unwrap();
    let file = File::open(&path).unwrap();
    let result = Model::load(OwnedFd::from(file));
    std::fs::remove_file(&path).ok();
    assert!(matches!(result, Err(OellError::Backend(_))));
}

#[test]
fn loads_from_fd_and_reports_info() {
    let Some(model) = model_from_env() else {
        eprintln!("OELL_TEST_GGUF absent : test ignoré");
        return;
    };
    let info = model.info().unwrap();
    assert!(info.n_layer > 0 && info.n_embd > 0 && info.n_vocab > 0, "{info:?}");
    assert!(info.tensors_bytes > 0 && info.n_params > 0);
    assert!(!info.desc.is_empty());
}

#[test]
fn tokenization_respects_the_special_flags() {
    let Some(model) = model_from_env() else {
        eprintln!("OELL_TEST_GGUF absent : test ignoré");
        return;
    };
    let info = model.info().unwrap();

    // texte vide : zéro jeton sans BOS ; seulement le BOS avec add_special
    assert_eq!(model.tokenize("", false, false).unwrap().len(), 0);

    // add_special ajoute exactement un BOS en tête
    let plain = model.tokenize("bonjour le monde", false, false).unwrap();
    let with_bos = model.tokenize("bonjour le monde", true, false).unwrap();
    assert!(!plain.is_empty());
    assert_eq!(with_bos.len(), plain.len() + 1);
    assert_eq!(with_bos[0], info.bos);

    // parse_special : « <|turn> » devient un jeton de contrôle unique… ou reste du texte ordinaire
    let parsed = model.tokenize("<|turn>user", false, true).unwrap();
    let literal = model.tokenize("<|turn>user", false, false).unwrap();
    let (text, kind) = model.piece_lossy(parsed[0], true).unwrap();
    if text == "<|turn>" {
        assert!(kind.is_special());
        assert!(literal.len() > 1 && literal[0] != parsed[0], "sans parse_special, le marqueur doit être découpé");
    }
    assert_ne!(kind, TokenKind::Other);

    // un identifiant hors vocabulaire est refusé proprement
    assert!(model.piece(info.n_vocab, true).is_none());
    assert!(model.piece(-1, true).is_none());
}

#[test]
fn count_tokens_is_stable_and_threadsafe() {
    let Some(model) = model_from_env() else {
        eprintln!("OELL_TEST_GGUF absent : test ignoré");
        return;
    };
    let model = std::sync::Arc::new(model);
    let expected = model.count_tokens("bonjour le monde, ça va ?").unwrap();
    let handles: Vec<_> = (0..4)
        .map(|_| {
            let m = model.clone();
            std::thread::spawn(move || {
                (0..50).all(|_| m.count_tokens("bonjour le monde, ça va ?").unwrap() == expected)
            })
        })
        .collect();
    for h in handles {
        assert!(h.join().unwrap());
    }
}
