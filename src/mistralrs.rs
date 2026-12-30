//! Backend d'inférence basé sur `mistral.rs` (pure Rust par défaut).
//!
//! Activé via la feature Cargo `mistralrs`. Conçu pour coexister avec `llama`
//! afin de comparer objectivement vitesse (tok/s prefill/decode), mémoire (RSS)
//! et pertinence sur la même base de code.

use std::os::fd::{AsRawFd, OwnedFd};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::Arc;

use crate::backend::Backend;
use crate::error::OellError;
use crate::inference::{Flow, GenRequest, GenStats, StopReason};
use crate::policy::Policy;
use crate::vision::DEFAULT_IMAGE_TOKENS;

/// Résout un descripteur Android/Linux en chemin `/proc/self/fd/<fd>` pour les APIs
/// qui attendent un `Path` sans dupliquer le fichier GGUF sur disque.
fn fd_path(fd: &OwnedFd) -> PathBuf {
    PathBuf::from(format!("/proc/self/fd/{}", fd.as_raw_fd()))
}

pub struct MistralRsBackend {
    runtime: tokio::runtime::Runtime,
    model_fd: Option<OwnedFd>,
    mmproj_fd: Option<OwnedFd>,
    policy: Option<Policy>,
    thermal_tier: Option<Arc<AtomicI32>>,
    image_tokens: u32,
    model: Option<mistralrs::Model>,
}

impl MistralRsBackend {
    pub fn new() -> Self {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("impossible d'initialiser le runtime tokio pour mistralrs");
        Self {
            runtime,
            model_fd: None,
            mmproj_fd: None,
            policy: None,
            thermal_tier: None,
            image_tokens: DEFAULT_IMAGE_TOKENS,
            model: None,
        }
    }

    /// Charge (une seule fois) le modèle GGUF dans `mistralrs`.
    /// À ajuster à la première compilation selon l'API exacte de `mistralrs 0.8.1`
    /// (`GgufModelBuilder` + support `mmproj` éventuel).
    fn ensure_loaded(&mut self) -> Result<&mistralrs::Model, OellError> {
        if self.model.is_none() {
            let model_fd = self
                .model_fd
                .as_ref()
                .ok_or_else(|| OellError::InvalidArgument("aucun modèle GGUF chargé".into()))?;
            let model_path = fd_path(model_fd);
            let dir = model_path
                .parent()
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_default();
            let file = model_path
                .file_name()
                .map(|f| f.to_string_lossy().into_owned())
                .unwrap_or_default();

            let built = self
                .runtime
                .block_on(async {
                    mistralrs::GgufModelBuilder::new(dir, vec![file])
                        .build()
                        .await
                })
                .map_err(|e| OellError::Backend(format!("mistralrs build: {e}")))?;
            self.model = Some(built);
        }
        Ok(self.model.as_ref().expect("modèle chargé"))
    }

    fn is_thermal_critical(&self) -> bool {
        self.thermal_tier
            .as_ref()
            .is_some_and(|t| t.load(Ordering::Relaxed) >= 3)
    }
}

impl Default for MistralRsBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl Backend for MistralRsBackend {
    fn load_model(&mut self, model: OwnedFd) -> Result<(), OellError> {
        self.model_fd = Some(model);
        self.model = None;
        Ok(())
    }

    fn load_projector(&mut self, mmproj: OwnedFd) -> Result<(), OellError> {
        self.mmproj_fd = Some(mmproj);
        Ok(())
    }

    fn rebuild_context(&mut self, policy: &Policy) -> Result<(), OellError> {
        // Les poids restent en mémoire : on met à jour la politique active sans recréer `self.model`.
        self.policy = Some(policy.clone());
        let _ = self.ensure_loaded()?;
        Ok(())
    }

    fn generate(
        &mut self,
        req: &GenRequest,
        cancel: &AtomicBool,
        on_piece: &mut dyn FnMut(&str) -> Flow,
    ) -> Result<GenStats, OellError> {
        if self.is_thermal_critical() {
            return Ok(GenStats {
                prompt_tokens: 0,
                generated_tokens: 0,
                stop: StopReason::Thermal,
            });
        }
        if cancel.load(Ordering::SeqCst) {
            return Ok(GenStats {
                prompt_tokens: 0,
                generated_tokens: 0,
                stop: StopReason::Cancelled,
            });
        }

        let _model = self.ensure_loaded()?;
        let _ = (req, on_piece);
        // TODO (après téléchargement Wi-Fi et premier `cargo check --features mistralrs -j 1`) :
        // brancher `stream_chat_request` avec sampling, images et comptage des jetons.
        Err(OellError::Backend(
            "mistralrs: streaming non encore câblé (voir TODO dans src/mistralrs.rs)".into(),
        ))
    }

    fn image_tokens(&self) -> u32 {
        self.image_tokens
    }

    fn set_thermal_tier(&mut self, tier: Arc<AtomicI32>) {
        self.thermal_tier = Some(tier);
    }

    fn set_image_tokens(&mut self, tokens: u32) {
        self.image_tokens = tokens;
    }

    fn unload_vision(&mut self) {
        self.mmproj_fd = None;
    }
}
