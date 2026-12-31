//! Backend d'inférence basé sur `mistral.rs` (pure Rust par défaut).
//!
//! Activé via la feature Cargo `mistralrs`. Conçu pour coexister avec `llama`
//! afin de comparer objectivement vitesse (tok/s prefill/decode), mémoire (RSS)
//! et pertinence sur la même base de code.

use std::os::fd::{AsRawFd, OwnedFd};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::Arc;

use mistralrs::{MultimodalMessages, RequestBuilder, Response, TextMessageRole};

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

fn thermal_critical(tier: &Option<Arc<AtomicI32>>) -> bool {
    tier.as_ref().is_some_and(|t| t.load(Ordering::Relaxed) >= 3)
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
    fn ensure_loaded(&mut self) -> Result<(), OellError> {
        if self.model.is_some() {
            return Ok(());
        }
        let model_fd = self
            .model_fd
            .as_ref()
            .ok_or_else(|| OellError::InvalidArgument("aucun modèle GGUF chargé".into()))?;
        let mut files = vec![model_fd.as_raw_fd().to_string()];
        if let Some(mmproj_fd) = self.mmproj_fd.as_ref() {
            files.push(mmproj_fd.as_raw_fd().to_string());
        }

        let built = self
            .runtime
            .block_on(async {
                mistralrs::GgufModelBuilder::new("/proc/self/fd".to_string(), files)
                    .with_force_cpu()
                    .with_max_num_seqs(1)
                    .with_prefix_cache_n(None.into())
                    .with_max_num_seqs(1)
                    .with_prefix_cache_n(None.into())
                    .build()
                    .await
            })
            .map_err(|e| OellError::Backend(format!("mistralrs build: {e}")))?;
        self.model = Some(built);
        Ok(())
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
        self.ensure_loaded()
    }

    fn generate(
        &mut self,
        req: &GenRequest,
        cancel: &AtomicBool,
        on_piece: &mut dyn FnMut(&str) -> Flow,
    ) -> Result<GenStats, OellError> {
        if thermal_critical(&self.thermal_tier) {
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

        self.ensure_loaded()?;
        let model = self.model.as_ref().expect("modèle chargé");
        let thermal = self.thermal_tier.clone();

        let mut builder = if req.images.is_empty() {
            RequestBuilder::new().add_message(TextMessageRole::User, req.prompt.clone())
        } else {
            let mut imgs = Vec::with_capacity(req.images.len());
            for raw in &req.images {
                let img = image::load_from_memory(raw)
                    .map_err(|e| OellError::InvalidArgument(format!("image invalide : {e}")))?;
                imgs.push(img);
            }
            let msgs = MultimodalMessages::new().add_image_message(
                TextMessageRole::User,
                req.prompt.clone(),
                imgs,
            );
            RequestBuilder::from(msgs)
        }
        .set_sampler_max_len(req.max_new_tokens as usize);

        if req.sampling.temperature > 0.0 {
            builder = builder.set_sampler_temperature(req.sampling.temperature as f64);
        }
        if req.sampling.top_p > 0.0 && req.sampling.top_p < 1.0 {
            builder = builder.set_sampler_topp(req.sampling.top_p as f64);
        }
        if req.sampling.top_k > 0 {
            builder = builder.set_sampler_topk(req.sampling.top_k as usize);
        }

        self.runtime.block_on(async {
            let mut stream = model
                .stream_chat_request(builder)
                .await
                .map_err(|e| OellError::Backend(format!("mistralrs stream: {e}")))?;

            let mut prompt_tokens: u32 = 0;
            let mut generated_tokens: u32 = 0;
            let mut stop = StopReason::EndOfTurn;

            while let Some(chunk) = stream.next().await {
                if thermal_critical(&thermal) {
                    stop = StopReason::Thermal;
                    break;
                }
                if cancel.load(Ordering::SeqCst) {
                    stop = StopReason::Cancelled;
                    break;
                }
                match chunk {
                    Response::Chunk(c) => {
                        if let Some(u) = c.usage {
                            prompt_tokens = u.prompt_tokens as u32;
                            generated_tokens = u.completion_tokens as u32;
                        }
                        if let Some(text) =
                            c.choices.first().and_then(|ch| ch.delta.content.as_ref())
                        {
                            if !text.is_empty() {
                                if on_piece(text) == Flow::Stop {
                                    stop = StopReason::Guard;
                                    break;
                                }
                            }
                        }
                    }
                    Response::InternalError(e) => {
                        return Err(OellError::Backend(format!("mistralrs: {e}")));
                    }
                    Response::ValidationError(e) => {
                        return Err(OellError::InvalidArgument(format!("mistralrs: {e}")));
                    }
                    _ => {}
                }
            }

            if generated_tokens >= req.max_new_tokens && stop == StopReason::EndOfTurn {
                stop = StopReason::MaxTokens;
            }

            Ok(GenStats {
                prompt_tokens,
                generated_tokens,
                stop,
            })
        })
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
