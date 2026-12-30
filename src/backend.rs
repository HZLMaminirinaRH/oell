//! Interface d'inférence. **Seul** point de contact avec llama.cpp / libmtmd.
//!
//! Contrat qui garantit « les poids restent chargés » : `load_model` n'est appelé qu'une fois ;
//! changer la politique n'appelle que `rebuild_context` (libère et recrée `llama_context`,
//! c.-à-d. KV cache + threads, sans toucher à `llama_model`).

use std::os::fd::OwnedFd;
use std::sync::atomic::AtomicBool;

use crate::error::OellError;
use crate::inference::{approx_tokens, Flow, GenRequest, GenStats};
use crate::policy::{CostModel, Policy};
use crate::template::Message;
use crate::vision::DEFAULT_IMAGE_TOKENS;

pub trait Backend: Send {
    /// Charge les poids depuis un fd **possédé** (fermé par le backend ou à la libération).
    fn load_model(&mut self, model: OwnedFd) -> Result<(), OellError>;

    /// Charge le projecteur multimodal (mmproj, GGUF).
    fn load_projector(&mut self, mmproj: OwnedFd) -> Result<(), OellError>;

    /// Recrée uniquement le contexte (n_ctx, threads). Les poids ne sont jamais rechargés.
    fn rebuild_context(&mut self, policy: &Policy) -> Result<(), OellError>;

    /// Un décodage d'un token pour faire résider en RAM les poids réellement utilisés.
    fn warmup(&mut self) -> Result<(), OellError> {
        Ok(())
    }

    /// Génère en flux. `on_piece` renvoie `Flow::Stop` pour interrompre ; `cancel` est surveillé
    /// à chaque token. Arrêt sur le jeton de fin de tour du modèle.
    fn generate(
        &mut self,
        req: &GenRequest,
        cancel: &AtomicBool,
        on_piece: &mut dyn FnMut(&str) -> Flow,
    ) -> Result<GenStats, OellError>;

    /// Vrai tokenizeur du modèle si disponible ; sinon estimation prudente.
    fn count_tokens(&self, text: &str) -> u32 {
        approx_tokens(text)
    }

    /// Rendu via le gabarit Jinja du GGUF (`tokenizer.chat_template`), équivalent de `--jinja`.
    /// `None` → repli sur `template::Gemma4Template`.
    fn render_chat(&self, _msgs: &[Message]) -> Option<String> {
        None
    }

    /// Coût mémoire mesuré (KV par token, buffers fixes) ; `None` → modèle de coût par défaut.
    fn cost_model(&self) -> Option<CostModel> {
        None
    }

    /// Tokens consommés par une image (à lire dans libmtmd pour le projecteur chargé).
    fn image_tokens(&self) -> u32 {
        DEFAULT_IMAGE_TOKENS
    }

    /// Palier thermique (0 à 3, voir `thermal`) à consulter pendant la génération. Sans effet par défaut.
    fn set_thermal_tier(&mut self, _tier: std::sync::Arc<std::sync::atomic::AtomicI32>) {}

    /// Détail d'analyse des images suivantes, en jetons. Sans effet par défaut.
    fn set_image_tokens(&mut self, _tokens: u32) {}

    /// Libère la mémoire du projecteur de vision s'il est résident (à la demande du système). Sans effet par défaut.
    fn unload_vision(&mut self) {}
}

/// Backend par défaut : **échoue explicitement**. Plus jamais de réponse factice « avec succès ».
pub struct NotLinkedBackend;

impl Backend for NotLinkedBackend {
    fn load_model(&mut self, _: OwnedFd) -> Result<(), OellError> {
        Err(OellError::BackendNotLinked)
    }
    fn load_projector(&mut self, _: OwnedFd) -> Result<(), OellError> {
        Err(OellError::BackendNotLinked)
    }
    fn rebuild_context(&mut self, _: &Policy) -> Result<(), OellError> {
        Err(OellError::BackendNotLinked)
    }
    fn generate(
        &mut self,
        _: &GenRequest,
        _: &AtomicBool,
        _: &mut dyn FnMut(&str) -> Flow,
    ) -> Result<GenStats, OellError> {
        Err(OellError::BackendNotLinked)
    }
}

/// Backend utilisé par la couche JNI : llama.cpp avec la feature `llama`, sinon un backend qui
/// échoue explicitement.
pub fn default_backend() -> Box<dyn Backend> {
    #[cfg(feature = "mistralrs")]
    {
        Box::new(crate::mistralrs::MistralRsBackend::new())
    }
    #[cfg(all(feature = "llama", not(feature = "mistralrs")))]
    {
        Box::new(crate::llama::LlamaBackend::new(crate::llama::LlamaOptions::default()))
    }
    #[cfg(not(any(feature = "llama", feature = "mistralrs")))]
    {
        Box::new(NotLinkedBackend)
    }
}

#[cfg(test)]
pub mod mock {
    use super::*;
    use crate::inference::StopReason;
    use std::sync::atomic::Ordering;
    use std::sync::{Arc, Mutex};

    #[derive(Default)]
    pub struct MockState {
        pub model_loads: u32,
        pub projector_loads: u32,
        pub warmups: u32,
        /// Historique des contextes construits (un par `rebuild_context` réussi).
        pub contexts: Vec<Policy>,
        pub fail_rebuild_for_ctx: Option<u32>,
        pub fail_all_rebuilds: bool,
        pub fail_generate: bool,
        /// Morceaux émis à chaque génération (une fois, ou en boucle si `cycle`).
        pub script: Vec<String>,
        pub cycle: bool,
        pub image_tokens: u32,
        /// Rendre avec le gabarit des Gemma 1 à 3.
        pub classic: bool,
        pub requests: Vec<GenRequest>,
    }

    pub struct MockBackend(pub Arc<Mutex<MockState>>);

    impl MockBackend {
        pub fn new() -> (Self, Arc<Mutex<MockState>>) {
            let st =
                Arc::new(Mutex::new(MockState { script: vec!["Bonjour".into(), " !".into()], ..Default::default() }));
            (Self(st.clone()), st)
        }
    }

    impl Backend for MockBackend {
        fn load_model(&mut self, _: OwnedFd) -> Result<(), OellError> {
            self.0.lock().unwrap().model_loads += 1;
            Ok(())
        }
        fn load_projector(&mut self, _: OwnedFd) -> Result<(), OellError> {
            self.0.lock().unwrap().projector_loads += 1;
            Ok(())
        }
        fn rebuild_context(&mut self, p: &Policy) -> Result<(), OellError> {
            let mut st = self.0.lock().unwrap();
            if st.fail_all_rebuilds || st.fail_rebuild_for_ctx == Some(p.n_ctx) {
                return Err(OellError::Backend("échec simulé de rebuild_context".into()));
            }
            st.contexts.push(p.clone());
            Ok(())
        }
        fn set_image_tokens(&mut self, tokens: u32) {
            self.0.lock().unwrap().image_tokens = tokens;
        }
        fn render_chat(&self, msgs: &[Message]) -> Option<String> {
            use crate::template::GemmaClassicTemplate;
            self.0.lock().unwrap().classic.then(|| GemmaClassicTemplate.render(msgs, false))
        }
        fn warmup(&mut self) -> Result<(), OellError> {
            self.0.lock().unwrap().warmups += 1;
            Ok(())
        }
        fn generate(
            &mut self,
            req: &GenRequest,
            cancel: &AtomicBool,
            on_piece: &mut dyn FnMut(&str) -> Flow,
        ) -> Result<GenStats, OellError> {
            let (script, cycle) = {
                let mut st = self.0.lock().unwrap();
                if st.fail_generate {
                    return Err(OellError::Backend("échec simulé de generate".into()));
                }
                st.requests.push(req.clone());
                (st.script.clone(), st.cycle)
            };
            let done = |n: u32, stop: StopReason| Ok(GenStats { prompt_tokens: 0, generated_tokens: n, stop });
            let (mut n, mut i) = (0u32, 0usize);
            loop {
                if script.is_empty() || (i >= script.len() && !cycle) {
                    return done(n, StopReason::EndOfTurn);
                }
                if i >= script.len() {
                    i = 0;
                }
                if n >= req.max_new_tokens {
                    return done(n, StopReason::MaxTokens);
                }
                if cancel.load(Ordering::SeqCst) {
                    return done(n, StopReason::Cancelled);
                }
                n += 1;
                if on_piece(&script[i]) == Flow::Stop {
                    return done(n, StopReason::Guard);
                }
                i += 1;
            }
        }
    }
}
