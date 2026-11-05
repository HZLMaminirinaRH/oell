//! Politique d'inférence : valeurs, contraintes (`Limits`), validation préalable et planification
//! à partir du budget mémoire mesuré à l'exécution.
//!
//! Défauts d'échantillonnage = recommandations de la fiche modèle Gemma 4
//! (température 1,0 · top_p 0,95 · top_k 64). Abaisser la température ne protège pas des boucles.

use std::ops::RangeInclusive;

use serde::{Deserialize, Serialize};

use crate::device::{Device, MB};
use crate::error::OellError;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Policy {
    pub n_ctx: u32,
    pub n_threads: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub repeat_penalty: f32,
}

impl Default for Policy {
    fn default() -> Self {
        Self { n_ctx: 4096, n_threads: 4, temperature: 1.0, top_p: 0.95, top_k: 64, repeat_penalty: 1.0 }
    }
}

/// Bornes dures : toute politique doit les respecter avant d'être appliquée.
#[derive(Clone, Debug)]
pub struct Limits {
    /// Crans de contexte, du plus grand au plus petit.
    pub ctx_ladder: Vec<u32>,
    pub threads_max: u32,
    pub temperature: RangeInclusive<f32>,
    pub top_p: RangeInclusive<f32>,
    pub top_k: RangeInclusive<u32>,
    pub repeat_penalty: RangeInclusive<f32>,
}

impl Limits {
    pub fn for_device(d: &Device) -> Self {
        Self {
            ctx_ladder: vec![4096, 3072, 2048, 1536, 1024],
            threads_max: d.logical_cores.clamp(1, 8),
            temperature: 0.2..=1.2,
            top_p: 0.5..=1.0,
            top_k: 1..=100,
            repeat_penalty: 1.0..=1.3,
        }
    }
    pub fn ctx_min(&self) -> u32 {
        *self.ctx_ladder.last().expect("ladder non vide")
    }
    pub fn ctx_max(&self) -> u32 {
        self.ctx_ladder[0]
    }
    /// Cran strictement inférieur à `ctx`.
    pub fn lower(&self, ctx: u32) -> Option<u32> {
        self.ctx_ladder.iter().copied().find(|&c| c < ctx)
    }
    /// Cran strictement supérieur à `ctx`.
    pub fn higher(&self, ctx: u32) -> Option<u32> {
        self.ctx_ladder.iter().rev().copied().find(|&c| c > ctx)
    }
    /// Plus grand cran ≤ `ctx` (ou le plus petit cran).
    pub fn at_most(&self, ctx: u32) -> u32 {
        self.ctx_ladder.iter().copied().find(|&c| c <= ctx).unwrap_or_else(|| self.ctx_min())
    }
}

fn okf(v: f32, r: &RangeInclusive<f32>) -> bool {
    v.is_finite() && r.contains(&v)
}

fn clampf(v: f32, r: &RangeInclusive<f32>, fallback: f32) -> f32 {
    if v.is_finite() {
        v.clamp(*r.start(), *r.end())
    } else {
        fallback
    }
}

impl Policy {
    /// Validation préalable : rien n'est appliqué au backend sans avoir passé ce contrôle.
    pub fn validate(&self, l: &Limits) -> Result<(), OellError> {
        let bad = |what: &str| Err(OellError::InvalidArgument(format!("politique hors bornes : {what}")));
        if !(l.ctx_min()..=l.ctx_max()).contains(&self.n_ctx) {
            return bad("n_ctx");
        }
        if !(1..=l.threads_max).contains(&self.n_threads) {
            return bad("n_threads");
        }
        if !okf(self.temperature, &l.temperature) {
            return bad("temperature");
        }
        if !okf(self.top_p, &l.top_p) {
            return bad("top_p");
        }
        if !l.top_k.contains(&self.top_k) {
            return bad("top_k");
        }
        if !okf(self.repeat_penalty, &l.repeat_penalty) {
            return bad("repeat_penalty");
        }
        Ok(())
    }

    /// Ramène chaque champ dans ses bornes (NaN → valeur nominale).
    pub fn clamped(mut self, l: &Limits) -> Self {
        let d = Policy::default();
        self.n_ctx = self.n_ctx.clamp(l.ctx_min(), l.ctx_max());
        self.n_threads = self.n_threads.clamp(1, l.threads_max);
        self.temperature = clampf(self.temperature, &l.temperature, d.temperature);
        self.top_p = clampf(self.top_p, &l.top_p, d.top_p);
        self.top_k = self.top_k.clamp(*l.top_k.start(), *l.top_k.end());
        self.repeat_penalty = clampf(self.repeat_penalty, &l.repeat_penalty, d.repeat_penalty);
        self
    }
}

/// Modèle de coût mémoire **anonyme** (hors poids mmap). Valeurs par défaut conservatrices ;
/// le backend doit les remplacer par une mesure (`Backend::cost_model`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CostModel {
    pub kv_bytes_per_token: u64,
    pub fixed_bytes: u64,
}

impl Default for CostModel {
    fn default() -> Self {
        Self { kv_bytes_per_token: 128 * 1024, fixed_bytes: 512 * MB }
    }
}

impl CostModel {
    pub fn anon_mb(&self, n_ctx: u32) -> u64 {
        (self.fixed_bytes + self.kv_bytes_per_token * n_ctx as u64).div_ceil(MB)
    }
}

pub struct PlanInput<'a> {
    pub device: &'a Device,
    pub limits: &'a Limits,
    pub cost: CostModel,
    /// Mémoire estimée du projecteur mmproj (0 s'il n'est pas chargé).
    pub vision_mb: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Planned {
    pub policy: Policy,
    pub budget_mb: u64,
    /// `true` si même le plus petit cran ne tient pas dans le budget (on démarre quand même :
    /// les poids sont en mmap ; le contrôleur surveille ensuite le thrash).
    pub degraded: bool,
}

/// Choisit le plus grand cran de contexte ≤ `ceiling.n_ctx` qui tient dans le budget courant.
/// Refuse (erreur) si la mémoire disponible est sous la marge de sécurité.
pub fn plan(input: &PlanInput, ceiling: &Policy) -> Result<Planned, OellError> {
    let d = input.device;
    let margin = d.safety_margin_mb();
    if d.mem_available_mb < margin {
        return Err(OellError::InsufficientMemory { available_mb: d.mem_available_mb, required_mb: margin });
    }
    let budget = d.spendable_mb();
    let mut policy = ceiling.clone();
    policy.n_threads = ceiling.n_threads.min(d.perf_cores.max(1)).min(input.limits.threads_max).max(1);

    let fits = |ctx: u32| input.cost.anon_mb(ctx) + input.vision_mb <= budget;
    let pick = input.limits.ctx_ladder.iter().copied().filter(|&c| c <= ceiling.n_ctx).find(|&c| fits(c));
    match pick {
        Some(ctx) => {
            policy.n_ctx = ctx;
            Ok(Planned { policy, budget_mb: budget, degraded: false })
        }
        None => {
            policy.n_ctx = input.limits.ctx_min();
            Ok(Planned { policy, budget_mb: budget, degraded: true })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dev(avail: u64) -> Device {
        Device { mem_total_mb: 4000, mem_available_mb: avail, logical_cores: 8, perf_cores: 4, ..Default::default() }
    }

    fn input<'a>(d: &'a Device, l: &'a Limits, vision_mb: u64) -> PlanInput<'a> {
        PlanInput { device: d, limits: l, cost: CostModel::default(), vision_mb }
    }

    #[test]
    fn validate_rejects_out_of_bounds_and_nan() {
        let l = Limits::for_device(&dev(2000));
        assert!(Policy::default().validate(&l).is_ok());
        assert!(Policy { n_ctx: 8192, ..Policy::default() }.validate(&l).is_err());
        assert!(Policy { n_threads: 0, ..Policy::default() }.validate(&l).is_err());
        assert!(Policy { temperature: f32::NAN, ..Policy::default() }.validate(&l).is_err());
        assert!(Policy { top_p: 1.5, ..Policy::default() }.validate(&l).is_err());
        assert!(Policy { top_k: 0, ..Policy::default() }.validate(&l).is_err());
        assert!(Policy { repeat_penalty: 2.0, ..Policy::default() }.validate(&l).is_err());
    }

    #[test]
    fn clamped_always_validates() {
        let l = Limits::for_device(&dev(2000));
        let wild =
            Policy { n_ctx: 99999, n_threads: 0, temperature: f32::NAN, top_p: -3.0, top_k: 9999, repeat_penalty: 9.0 };
        assert!(wild.clamped(&l).validate(&l).is_ok());
    }

    #[test]
    fn ladder_navigation() {
        let l = Limits::for_device(&dev(2000));
        assert_eq!(l.lower(4096), Some(3072));
        assert_eq!(l.lower(1024), None);
        assert_eq!(l.higher(2048), Some(3072));
        assert_eq!(l.higher(4096), None);
        assert_eq!(l.at_most(3500), 3072);
        assert_eq!(l.at_most(10), 1024);
    }

    #[test]
    fn plan_scales_with_available_memory() {
        let l = Limits::for_device(&dev(0));
        let c = Policy::default();
        // marge = 512 ; coût(4096) = 1024 Mo, coût(2048) = 768 Mo, coût(1024) = 640 Mo
        let rich = plan(&input(&dev(3000), &l, 0), &c).unwrap();
        assert_eq!((rich.policy.n_ctx, rich.degraded), (4096, false));
        let mid = plan(&input(&dev(1300), &l, 0), &c).unwrap(); // budget 788 → 2048 (768)
        assert_eq!((mid.policy.n_ctx, mid.degraded), (2048, false));
        let tight = plan(&input(&dev(700), &l, 0), &c).unwrap(); // budget 188 → rien ne tient
        assert_eq!((tight.policy.n_ctx, tight.degraded), (1024, true));
    }

    #[test]
    fn plan_respects_ceiling_vision_and_floor() {
        let l = Limits::for_device(&dev(0));
        let capped = Policy { n_ctx: 2048, ..Policy::default() };
        assert_eq!(plan(&input(&dev(8000), &l, 0), &capped).unwrap().policy.n_ctx, 2048);
        // le projecteur (≈ 800 Mo) réduit le contexte atteignable
        // budget 2100 − 512 = 1588 Mo : 4096 (1024+800) et 3072 (896+800) ne tiennent plus, 2048 (768+800) oui
        let with_vision = plan(&input(&dev(2100), &l, 800), &Policy::default()).unwrap();
        assert_eq!((with_vision.policy.n_ctx, with_vision.degraded), (2048, false));
        assert_eq!(plan(&input(&dev(2100), &l, 0), &Policy::default()).unwrap().policy.n_ctx, 4096);
        // sous la marge de sécurité : refus net
        assert!(matches!(
            plan(&input(&dev(400), &l, 0), &Policy::default()),
            Err(OellError::InsufficientMemory { .. })
        ));
    }

    #[test]
    fn threads_follow_performance_cores() {
        let l = Limits::for_device(&dev(0));
        let p = plan(&input(&dev(3000), &l, 0), &Policy { n_threads: 8, ..Policy::default() }).unwrap();
        assert_eq!(p.policy.n_threads, 4);
    }
}
