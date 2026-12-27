//! Régulation thermique de la génération.
//!
//! Android fournit deux mesures (Kotlin les lit dans `PowerManager` et les transmet) :
//! - le statut thermique : 0 aucun, 1 léger, 2 modéré, 3 sévère, 4 critique, 5 urgence, 6 extinction ;
//! - la marge thermique prévisionnelle : 1,0 correspond au seuil de bridage sévère (NaN si le téléphone ne la fournit pas).
//!
//! La *pression* en retient le pire : la marge, mais jamais moins que le plancher du statut. La réponse est graduée,
//! sur l'échelle d'Android et non sur les degrés d'un appareil :
//! - d'abord les **paliers** (moins de threads, puis sans attente active), dès 0,8 ;
//! - ensuite seulement des **pauses**, au-delà du seuil sévère (1,0), jusqu'à 3 fois le temps de calcul à 1,5 ;
//! - à partir de 1,5 (statut critique), la génération s'arrête.

use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Pression d'entrée des paliers : tiède (statut modéré, sans perte de débit mesurée), chaud (près du seuil sévère,
/// la seule étape qui coupe l'attente active et coûte du débit), très chaud (statut sévère).
pub const TIERS: [f32; 3] = [0.8, 0.95, PRESSURE_SEVERE];
/// Pour redescendre d'un palier, la pression doit repasser sous son seuil moins cette marge (pas de va-et-vient).
const TIER_MARGIN: f32 = 0.05;
/// Seuil de bridage sévère annoncé par Android (marge = 1,0).
pub const PRESSURE_SEVERE: f32 = 1.0;
/// Pression à partir de laquelle on arrête (statut critique ou pire).
pub const PRESSURE_STOP: f32 = 1.5;
/// Rapport pause / travail maximal.
const MAX_RATIO: f32 = 3.0;
/// Une pause ne dépasse jamais cette durée, quel que soit le temps de calcul du jeton.
pub const MAX_PAUSE: Duration = Duration::from_secs(2);
/// Une pause se découpe en tranches, pour que « Arrêter » reste immédiat.
const SLICE: Duration = Duration::from_millis(50);

/// Pression thermique à partir du statut Android et de la marge prévisionnelle.
pub fn pressure(status: i32, headroom: f32) -> f32 {
    let from_headroom = if headroom.is_finite() { headroom.max(0.0) } else { 0.0 };
    let floor = match status {
        i32::MIN..=0 => 0.0,
        1 => 0.5,
        2 => 0.8,
        3 => PRESSURE_SEVERE,
        _ => PRESSURE_STOP,
    };
    from_headroom.max(floor)
}

/// Rapport pause / travail à appliquer après chaque jeton.
pub fn pause_ratio(pressure: f32) -> f32 {
    if pressure.is_nan() || pressure <= PRESSURE_SEVERE {
        0.0
    } else {
        ((pressure - PRESSURE_SEVERE) * 6.0).min(MAX_RATIO)
    }
}

/// Palier (0 frais à 3 très chaud) pour cette pression, sachant le palier en cours.
pub fn tier(pressure: f32, previous: i32) -> i32 {
    let above = |margin: f32| TIERS.iter().filter(|&&t| pressure >= t - margin).count() as i32;
    let entered = above(0.0);
    if entered >= previous {
        entered
    } else {
        previous.min(above(TIER_MARGIN))
    }
}

/// Réglage de calcul d'un palier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gear {
    pub threads: u32,
    /// Attente active des threads de ggml (0 = aucune, 50 = défaut).
    pub poll: u32,
}

/// Les quatre réglages à partir des `base` threads choisis par la politique ; jamais sous 2 (ou `base` si moindre).
pub fn gears(base: u32) -> [Gear; 4] {
    let floor = base.min(2);
    let less = |n: u32| base.saturating_sub(n).max(floor);
    [
        Gear { threads: base, poll: 50 },
        Gear { threads: less(1), poll: 50 },
        Gear { threads: less(1), poll: 0 },
        Gear { threads: less(2), poll: 0 },
    ]
}

/// La génération doit-elle s'arrêter ?
pub fn should_stop(pressure: f32) -> bool {
    pressure >= PRESSURE_STOP
}

/// Pression partagée sans verrou entre le fil Kotlin qui la mesure et le fil de génération qui la lit.
#[derive(Debug, Default)]
pub struct ThermalState {
    pressure: AtomicU32,
    /// Palier en cours, lu par le moteur entre deux calculs.
    tier: Arc<AtomicI32>,
    /// Plus haut palier atteint depuis le dernier [`ThermalState::start_measure`].
    peak: AtomicI32,
}

impl ThermalState {
    pub fn set(&self, pressure: f32) {
        let p = if pressure.is_nan() { 0.0 } else { pressure.clamp(0.0, 3.0) };
        self.pressure.store(p.to_bits(), Ordering::Relaxed);
        let next = tier(p, self.tier.load(Ordering::Relaxed));
        self.tier.store(next, Ordering::Relaxed);
        self.peak.fetch_max(next, Ordering::Relaxed);
    }

    pub fn tier_source(&self) -> Arc<AtomicI32> {
        Arc::clone(&self.tier)
    }

    pub fn start_measure(&self) {
        self.peak.store(self.tier.load(Ordering::Relaxed), Ordering::Relaxed);
    }

    pub fn peak(&self) -> i32 {
        self.peak.load(Ordering::Relaxed)
    }

    pub fn get(&self) -> f32 {
        f32::from_bits(self.pressure.load(Ordering::Relaxed))
    }
}

/// Dort jusqu'à `total`, par tranches, sauf si `cancel` passe à vrai. Rend la durée réellement dormie.
fn sleep_unless_cancelled(total: Duration, cancel: &AtomicBool) -> Duration {
    let start = Instant::now();
    while let Some(left) = total.checked_sub(start.elapsed()) {
        if left.is_zero() || cancel.load(Ordering::Relaxed) {
            break;
        }
        std::thread::sleep(left.min(SLICE));
    }
    start.elapsed().min(total)
}

/// Cadence la génération : à appeler après chaque jeton émis.
pub struct Pacer<'a> {
    state: &'a ThermalState,
    cancel: &'a AtomicBool,
    last: Option<Instant>,
    paused: Duration,
}

impl<'a> Pacer<'a> {
    pub fn new(state: &'a ThermalState, cancel: &'a AtomicBool) -> Self {
        Self { state, cancel, last: None, paused: Duration::ZERO }
    }

    /// Rend `false` si la génération doit s'arrêter (pression critique). Sinon, insère la pause voulue.
    /// Le premier jeton n'est jamais suivi d'une pause : le temps écoulé avant lui contient tout le prompt.
    pub fn after_token(&mut self) -> bool {
        let pressure = self.state.get();
        if should_stop(pressure) {
            return false;
        }
        if let Some(last) = self.last {
            let ratio = pause_ratio(pressure);
            if ratio > 0.0 {
                let pause = last.elapsed().mul_f32(ratio).min(MAX_PAUSE);
                self.paused += sleep_unless_cancelled(pause, self.cancel);
            }
        }
        self.last = Some(Instant::now());
        true
    }

    /// Total des pauses insérées.
    pub fn paused(&self) -> Duration {
        self.paused
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pressure_takes_the_worst_of_headroom_and_status() {
        assert_eq!(pressure(0, 0.3), 0.3);
        assert_eq!(pressure(0, f32::NAN), 0.0); // pas de prévision : on se fie au statut seul
        assert_eq!(pressure(2, 0.1), 0.8); // le plancher du statut l'emporte
        assert_eq!(pressure(1, 0.9), 0.9);
        assert_eq!(pressure(3, 0.2), PRESSURE_SEVERE);
        assert_eq!(pressure(4, 0.0), PRESSURE_STOP);
        assert_eq!(pressure(-1, -0.5), 0.0);
    }

    #[test]
    fn pause_ratio_is_continuous_and_monotonic() {
        assert_eq!(pause_ratio(0.0), 0.0);
        assert_eq!(pause_ratio(PRESSURE_SEVERE), 0.0); // les paliers suffisent jusque-là
        assert_eq!(pause_ratio(f32::NAN), 0.0);
        assert!((pause_ratio(1.25) - 1.5).abs() < 1e-5);
        assert!((pause_ratio(PRESSURE_STOP) - 3.0).abs() < 1e-5);
        let mut previous = 0.0;
        for i in 0..=300 {
            let ratio = pause_ratio(i as f32 / 100.0);
            assert!(ratio >= previous, "régression à {i}");
            previous = ratio;
        }
    }

    #[test]
    fn only_a_critical_pressure_stops() {
        assert!(!should_stop(1.49));
        assert!(should_stop(PRESSURE_STOP));
    }

    #[test]
    fn state_clamps_and_ignores_nan() {
        let s = ThermalState::default();
        s.set(f32::NAN);
        assert_eq!(s.get(), 0.0);
        s.set(9.0);
        assert_eq!(s.get(), 3.0);
        s.set(0.75);
        assert_eq!(s.get(), 0.75);
    }

    #[test]
    fn tiers_follow_android_and_do_not_flap() {
        let at = |status, headroom| tier(pressure(status, headroom), 0);
        assert_eq!([at(0, 0.75), at(2, f32::NAN), at(0, 0.95), at(3, f32::NAN)], [0, 1, 2, 3]);
        assert_eq!(tier(0.78, 1), 1, "sous le seuil mais dans la marge");
        assert_eq!(tier(0.7, 1), 0);
        assert_eq!(tier(0.92, 3), 2);
        assert_eq!(tier(0.2, 3), 0);
        assert_eq!(tier(1.1, 0), 3);
    }

    #[test]
    fn gears_reduce_threads_then_polling() {
        let g = |n| gears(n).map(|g| (g.threads, g.poll));
        assert_eq!(g(4), [(4, 50), (3, 50), (3, 0), (2, 0)]);
        assert_eq!(g(2), [(2, 50), (2, 50), (2, 0), (2, 0)]);
        assert_eq!(g(1), [(1, 50), (1, 50), (1, 0), (1, 0)]);
    }

    #[test]
    fn the_peak_tier_is_remembered_for_one_answer() {
        let state = ThermalState::default();
        state.set(0.85);
        state.set(0.1);
        assert_eq!((state.tier_source().load(Ordering::Relaxed), state.peak()), (0, 1));
        state.start_measure();
        assert_eq!(state.peak(), 0);
    }

    #[test]
    fn pacer_does_not_pause_when_cool() {
        let state = ThermalState::default();
        let cancel = AtomicBool::new(false);
        let mut pacer = Pacer::new(&state, &cancel);
        for _ in 0..5 {
            assert!(pacer.after_token());
        }
        assert_eq!(pacer.paused(), Duration::ZERO);
    }

    #[test]
    fn pacer_pauses_in_proportion_to_work_time() {
        let state = ThermalState::default();
        state.set(PRESSURE_SEVERE + 1.0 / 6.0); // rapport 1,0 : autant de pause que de travail
        let cancel = AtomicBool::new(false);
        let mut pacer = Pacer::new(&state, &cancel);
        assert!(pacer.after_token()); // premier jeton : jamais de pause
        std::thread::sleep(Duration::from_millis(40));
        assert!(pacer.after_token());
        let paused = pacer.paused();
        assert!(paused >= Duration::from_millis(30) && paused <= Duration::from_millis(400), "{paused:?}");
    }

    #[test]
    fn a_pause_is_interrupted_by_cancellation() {
        let state = ThermalState::default();
        state.set(1.4); // rapport 2,6 : la pause durerait ≈ 260 ms
        let cancel = AtomicBool::new(true);
        let mut pacer = Pacer::new(&state, &cancel);
        assert!(pacer.after_token());
        std::thread::sleep(Duration::from_millis(100));
        let t = Instant::now();
        assert!(pacer.after_token());
        assert!(t.elapsed() < Duration::from_millis(60), "pause non interrompue : {:?}", t.elapsed());
    }

    #[test]
    fn a_critical_pressure_makes_the_pacer_ask_to_stop() {
        let state = ThermalState::default();
        state.set(PRESSURE_STOP);
        let cancel = AtomicBool::new(false);
        let mut pacer = Pacer::new(&state, &cancel);
        assert!(!pacer.after_token());
    }
}
