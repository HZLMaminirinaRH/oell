//! Contrôleur adaptatif : transforme des **mesures réelles** en propositions de politique,
//! avec hystérésis, bornes (`Limits`) et retour arrière (`last_good`).
//!
//! Ce n'est ni bayésien ni stochastique : un contrôleur à règles, borné et reproductible.
//! Il ne décide que de la configuration d'inférence ; les poids du modèle ne sont jamais touchés.

use crate::policy::{Limits, Policy};

/// Au-delà, on considère que les poids mmap ne tiennent plus en RAM (thrash).
pub const THRASH_FAULTS_PER_S: f32 = 50.0;
/// Observations consécutives de pression avant de réduire.
pub const DOWN_STREAK: u32 = 2;
/// Observations consécutives de marge avant de ré-augmenter (plus prudent que pour réduire).
pub const UP_STREAK: u32 = 3;
/// Pas de `repeat_penalty` quand une boucle est détectée.
pub const LOOP_STEP: f32 = 0.05;
/// Générations propres avant de relâcher `repeat_penalty` d'un pas vers sa valeur nominale.
pub const CLEAN_TO_RELAX: u32 = 5;
/// Débit visé pour le score de vitesse (diagnostic uniquement).
pub const TARGET_TOK_S: f32 = 10.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Observation {
    pub tok_per_s: f32,
    /// Plus grand contexte que le budget mémoire *actuel* permet (résultat de `plan`).
    pub affordable_ctx: u32,
    pub major_faults_per_s: f32,
    pub loop_detected: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Decision {
    Keep,
    Change(Policy),
}

pub struct Controller {
    limits: Limits,
    ceiling: Policy,
    current: Policy,
    last_good: Policy,
    down: u32,
    up: u32,
    clean: u32,
}

fn unit(x: f32) -> f32 {
    if x.is_finite() {
        x.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

impl Controller {
    /// `ceiling` : plafond demandé par l'appelant (jamais dépassé). `initial` : politique en service.
    pub fn new(ceiling: Policy, initial: Policy, limits: Limits) -> Self {
        Self { limits, ceiling, last_good: initial.clone(), current: initial, down: 0, up: 0, clean: 0 }
    }

    pub fn current(&self) -> &Policy {
        &self.current
    }
    pub fn ceiling(&self) -> &Policy {
        &self.ceiling
    }

    /// À appeler après application réussie au backend.
    pub fn set_current(&mut self, p: Policy) {
        self.current = p;
    }
    /// La politique courante a mené une génération à terme : elle devient le point de retour.
    pub fn commit(&mut self) {
        self.last_good = self.current.clone();
    }
    /// Retour arrière : renvoie la dernière politique éprouvée (et la remet en service).
    pub fn rollback(&mut self) -> Policy {
        self.current = self.last_good.clone();
        self.current.clone()
    }

    /// Score de diagnostic dans [0, 1] (les poids somment à 1 : le maximum est atteignable).
    pub fn utility(&self, o: &Observation) -> f32 {
        let s_speed = unit(o.tok_per_s / TARGET_TOK_S);
        let s_mem = unit(o.affordable_ctx as f32 / self.ceiling.n_ctx as f32);
        let p_loop = if o.loop_detected { 0.3 } else { 0.0 };
        let p_thrash = unit(o.major_faults_per_s / (2.0 * THRASH_FAULTS_PER_S)) * 0.3;
        unit(0.5 * s_speed + 0.5 * s_mem - p_loop - p_thrash)
    }

    pub fn observe(&mut self, o: &Observation) -> Decision {
        let cur_ctx = self.current.n_ctx;
        let thrash = o.major_faults_per_s > THRASH_FAULTS_PER_S;
        let want_down = thrash || o.affordable_ctx < cur_ctx;
        let want_up = !thrash && o.affordable_ctx > cur_ctx && cur_ctx < self.ceiling.n_ctx;
        self.down = if want_down { self.down + 1 } else { 0 };
        self.up = if want_up { self.up + 1 } else { 0 };

        let mut next = self.current.clone();

        // 1) Boucle : durcir la pénalité de répétition. On ne baisse JAMAIS la température :
        //    une génération quasi gloutonne boucle davantage, pas moins.
        if o.loop_detected {
            next.repeat_penalty += LOOP_STEP;
            self.clean = 0;
        } else {
            self.clean += 1;
            if self.clean >= CLEAN_TO_RELAX && next.repeat_penalty > self.ceiling.repeat_penalty {
                next.repeat_penalty = (next.repeat_penalty - LOOP_STEP).max(self.ceiling.repeat_penalty);
                self.clean = 0;
            }
        }

        // 2) Mémoire : réduire vite (2 mesures), remonter lentement (3 mesures), toujours d'un cran.
        if self.down >= DOWN_STREAK {
            let target = if o.affordable_ctx < cur_ctx {
                self.limits.at_most(o.affordable_ctx)
            } else {
                self.limits.lower(cur_ctx).unwrap_or(cur_ctx)
            };
            if target < cur_ctx {
                next.n_ctx = target;
            } else if next.n_threads > 1 {
                next.n_threads -= 1; // dernier recours quand le contexte est déjà au minimum
            }
            self.down = 0;
        } else if self.up >= UP_STREAK {
            if let Some(h) = self.limits.higher(cur_ctx) {
                if h <= o.affordable_ctx.min(self.ceiling.n_ctx) {
                    next.n_ctx = h;
                }
            }
            self.up = 0;
        }

        let next = next.clamped(&self.limits);
        if next == self.current {
            Decision::Keep
        } else {
            Decision::Change(next)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Device;

    fn ctl(ctx: u32) -> Controller {
        let limits = Limits::for_device(&Device { logical_cores: 8, ..Default::default() });
        let ceiling = Policy::default();
        Controller::new(ceiling.clone(), Policy { n_ctx: ctx, ..ceiling }, limits)
    }

    fn obs(affordable: u32) -> Observation {
        Observation { tok_per_s: 8.0, affordable_ctx: affordable, major_faults_per_s: 0.0, loop_detected: false }
    }

    #[test]
    fn stable_means_keep() {
        let mut c = ctl(4096);
        for _ in 0..20 {
            assert_eq!(c.observe(&obs(4096)), Decision::Keep);
        }
    }

    #[test]
    fn pressure_needs_two_observations_then_steps_down_once() {
        let mut c = ctl(4096);
        assert_eq!(c.observe(&obs(2048)), Decision::Keep);
        match c.observe(&obs(2048)) {
            Decision::Change(p) => assert_eq!(p.n_ctx, 2048),
            d => panic!("attendu Change, obtenu {d:?}"),
        }
    }

    #[test]
    fn thrash_forces_one_rung_down() {
        let mut c = ctl(4096);
        let o = Observation { major_faults_per_s: 500.0, ..obs(4096) };
        assert_eq!(c.observe(&o), Decision::Keep);
        match c.observe(&o) {
            Decision::Change(p) => assert_eq!(p.n_ctx, 3072),
            d => panic!("{d:?}"),
        }
    }

    #[test]
    fn at_minimum_context_threads_are_reduced_last() {
        let mut c = ctl(1024);
        let o = Observation { major_faults_per_s: 500.0, ..obs(1024) };
        c.observe(&o);
        match c.observe(&o) {
            Decision::Change(p) => assert_eq!((p.n_ctx, p.n_threads), (1024, 3)),
            d => panic!("{d:?}"),
        }
    }

    #[test]
    fn recovery_is_slower_and_capped_by_ceiling() {
        let mut c = ctl(2048);
        assert_eq!(c.observe(&obs(4096)), Decision::Keep);
        assert_eq!(c.observe(&obs(4096)), Decision::Keep);
        match c.observe(&obs(4096)) {
            Decision::Change(p) => assert_eq!(p.n_ctx, 3072),
            d => panic!("{d:?}"),
        }
        // plafond demandé 2048 : jamais au-dessus
        let limits = Limits::for_device(&Device { logical_cores: 8, ..Default::default() });
        let cap = Policy { n_ctx: 2048, ..Policy::default() };
        let mut capped = Controller::new(cap.clone(), cap, limits);
        for _ in 0..10 {
            assert_eq!(capped.observe(&obs(4096)), Decision::Keep);
        }
    }

    #[test]
    fn loop_raises_penalty_never_lowers_temperature_then_relaxes() {
        let mut c = ctl(4096);
        let looped = Observation { loop_detected: true, ..obs(4096) };
        let Decision::Change(p) = c.observe(&looped) else { panic!("attendu Change") };
        assert!(p.repeat_penalty > 1.0);
        assert_eq!(p.temperature, Policy::default().temperature);
        c.set_current(p);
        let mut relaxed = false;
        for _ in 0..CLEAN_TO_RELAX {
            if let Decision::Change(p) = c.observe(&obs(4096)) {
                assert!(p.repeat_penalty < 1.05 + 1e-6);
                relaxed = true;
            }
        }
        assert!(relaxed);
    }

    #[test]
    fn repeat_penalty_is_bounded() {
        let mut c = ctl(4096);
        let looped = Observation { loop_detected: true, ..obs(4096) };
        for _ in 0..50 {
            if let Decision::Change(p) = c.observe(&looped) {
                c.set_current(p);
            }
        }
        assert!(c.current().repeat_penalty <= 1.3 + 1e-6);
    }

    #[test]
    fn rollback_restores_last_committed_policy() {
        let mut c = ctl(4096);
        c.commit();
        c.set_current(Policy { n_ctx: 2048, ..Policy::default() });
        assert_eq!(c.rollback().n_ctx, 4096);
        assert_eq!(c.current().n_ctx, 4096);
    }

    #[test]
    fn utility_stays_in_unit_interval_and_can_reach_one() {
        let c = ctl(4096);
        let best = Observation { tok_per_s: 50.0, affordable_ctx: 4096, major_faults_per_s: 0.0, loop_detected: false };
        assert!((c.utility(&best) - 1.0).abs() < 1e-6);
        let worst =
            Observation { tok_per_s: f32::NAN, affordable_ctx: 0, major_faults_per_s: 1e9, loop_detected: true };
        assert_eq!(c.utility(&worst), 0.0);
    }
}
