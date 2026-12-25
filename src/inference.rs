//! Types de requête/réponse d'inférence, ajustement de l'historique à la fenêtre de contexte
//! (le « c-4096 » : jamais plus de `n_ctx` tokens) et détection de boucles **en cours de génération**.

use crate::error::OellError;
use crate::policy::Policy;
use crate::template::{Message, Role};

pub const DEFAULT_MAX_NEW: u32 = 1024;
pub const MAX_NEW_CAP: u32 = 4096;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampling {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub repeat_penalty: f32,
}

impl From<&Policy> for Sampling {
    fn from(p: &Policy) -> Self {
        Self { temperature: p.temperature, top_p: p.top_p, top_k: p.top_k, repeat_penalty: p.repeat_penalty }
    }
}

#[derive(Clone, Debug)]
pub struct GenRequest {
    pub prompt: String,
    pub images: Vec<Vec<u8>>,
    pub max_new_tokens: u32,
    pub sampling: Sampling,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopReason {
    EndOfTurn,
    MaxTokens,
    Cancelled,
    Guard,
    /// Arrêt décidé par la régulation thermique (état critique de l'appareil).
    Thermal,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Flow {
    Continue,
    Stop,
}

#[derive(Clone, Copy, Debug)]
pub struct GenStats {
    pub prompt_tokens: u32,
    pub generated_tokens: u32,
    pub stop: StopReason,
}

/// Estimation prudente (octets / 3) quand le backend n'a pas de vrai tokenizeur.
/// Surestime l'anglais/français (~4 car./token) et reste correcte pour le CJK (~1 car./token).
pub fn approx_tokens(s: &str) -> u32 {
    (s.len() as u32).div_ceil(3)
}

/// Tokens réservés par message pour les marqueurs de tour du gabarit.
const PER_MESSAGE_OVERHEAD: u32 = 8;

/// Ajuste l'historique au budget de prompt : on garde le message système et le dernier message
/// utilisateur, et on retire les plus anciens tours (par paires, sans laisser de réponse orpheline).
pub fn fit_messages(
    mut msgs: Vec<Message>,
    budget: u32,
    count: &dyn Fn(&str) -> u32,
) -> Result<Vec<Message>, OellError> {
    if msgs.last().map(|m| m.role) != Some(Role::User) {
        return Err(OellError::InvalidArgument("le dernier message doit être de rôle user".into()));
    }
    let cost = |m: &Message| count(&m.content).saturating_add(PER_MESSAGE_OVERHEAD);
    // + une marge pour l'invite de génération (`<|turn>model\n`)
    let mut total: u32 = msgs.iter().map(cost).sum::<u32>() + PER_MESSAGE_OVERHEAD;
    let first_droppable = |v: &Vec<Message>| v.iter().position(|m| m.role != Role::System);
    while total > budget {
        match first_droppable(&msgs) {
            Some(i) if i + 1 < msgs.len() => {
                total -= cost(&msgs[i]);
                msgs.remove(i);
                // ne jamais laisser une réponse du modèle en tête de conversation
                while let Some(j) = first_droppable(&msgs) {
                    if j + 1 < msgs.len() && msgs[j].role == Role::Assistant {
                        total -= cost(&msgs[j]);
                        msgs.remove(j);
                    } else {
                        break;
                    }
                }
            }
            _ => return Err(OellError::PromptTooLong { tokens: total, budget }),
        }
    }
    Ok(msgs)
}

/// Fin de réponse toujours recopiée à la reprise, quitte à oublier de vieux échanges.
const RESUME_MIN_TAIL: u32 = 256;

/// Prépare la reprise d'une réponse coupée. `msgs` est l'historique **sans** cette réponse : il est ajusté au
/// budget diminué de ce qu'elle occupe. Pour ne pas perdre les échanges précédents (le document ou le code dont on
/// parle), c'est d'abord la réponse qu'on raccourcit : seule sa fin, qui suffit à enchaîner, est alors recopiée.
/// Elle ne dépasse jamais la moitié du budget. Rend l'historique et la partie de la réponse à recopier.
pub fn fit_resume<'a>(
    msgs: Vec<Message>,
    reply: &'a str,
    budget: u32,
    count: &dyn Fn(&str) -> u32,
) -> Result<(Vec<Message>, &'a str), OellError> {
    let last_user = msgs.iter().rposition(|m| m.role == Role::User);
    let fixed = msgs
        .iter()
        .enumerate()
        .filter(|(i, m)| m.role == Role::System || Some(*i) == last_user)
        .map(|(_, m)| count(&m.content).saturating_add(PER_MESSAGE_OVERHEAD))
        .fold(PER_MESSAGE_OVERHEAD, u32::saturating_add);
    let history = msgs
        .iter()
        .map(|m| count(&m.content).saturating_add(PER_MESSAGE_OVERHEAD))
        .fold(PER_MESSAGE_OVERHEAD, u32::saturating_add);
    // Place laissée par l'historique entier, mais jamais moins que de quoi reprendre le fil.
    let room = budget.saturating_sub(history).max(RESUME_MIN_TAIL);
    let limit = room.min(budget / 2).min(budget.saturating_sub(fixed));
    if limit == 0 {
        return Err(OellError::PromptTooLong { tokens: fixed.saturating_add(count(reply)), budget });
    }
    let kept = tail_within(reply, limit, count);
    let fitted = crate::recall::fit_with_recall(msgs, budget - count(kept), count)?;
    Ok((fitted, kept))
}

/// Plus longue fin de `s` tenant dans `limit` jetons (dichotomie sur les frontières de caractères).
pub(crate) fn tail_within<'a>(s: &'a str, limit: u32, count: &dyn Fn(&str) -> u32) -> &'a str {
    if count(s) <= limit {
        return s;
    }
    let starts: Vec<usize> = s.char_indices().map(|(i, _)| i).chain(std::iter::once(s.len())).collect();
    let first = starts.partition_point(|&i| count(&s[i..]) > limit);
    starts.get(first).map_or("", |&i| &s[i..])
}

// ───────────────────────── détection de boucles ─────────────────────────

const SUFFIX_CHARS: usize = 64;
const WINDOW_CHARS: usize = 1024;
const MIN_REPEATS: usize = 3;

/// Octet de départ des `n` derniers caractères de `s`.
fn tail_start(s: &str, n: usize) -> usize {
    s.char_indices().rev().nth(n.saturating_sub(1)).map_or(0, |(i, _)| i)
}

/// Accumule le texte généré et signale une boucle : les 64 derniers caractères réapparaissent
/// au moins 3 fois (sans chevauchement) dans les 1024 derniers. Au déclenchement, le texte est
/// tronqué après la première occurrence.
#[derive(Default)]
pub struct RepetitionGuard {
    text: String,
    tripped: bool,
}

impl RepetitionGuard {
    pub fn new() -> Self {
        Self::default()
    }

    /// Ajoute un morceau ; renvoie `true` s'il faut arrêter la génération.
    pub fn push(&mut self, piece: &str) -> bool {
        if self.tripped {
            return true;
        }
        self.text.push_str(piece);
        if self.text.len() < SUFFIX_CHARS * MIN_REPEATS {
            return false;
        }
        let suffix_start = tail_start(&self.text, SUFFIX_CHARS);
        let window_start = tail_start(&self.text, WINDOW_CHARS);
        let window = &self.text[window_start..];
        let suffix = &self.text[suffix_start..];
        if window.matches(suffix).count() >= MIN_REPEATS {
            let first = window.find(suffix).unwrap_or(0);
            let cut = window_start + first + suffix.len();
            self.text.truncate(cut);
            self.tripped = true;
            return true;
        }
        false
    }

    pub fn tripped(&self) -> bool {
        self.tripped
    }

    pub fn into_text(self) -> String {
        self.text
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn m(role: Role, n: usize) -> Message {
        Message { role, content: "x".repeat(n) }
    }
    // 1 token = 1 caractère, pour des calculs lisibles
    fn count(s: &str) -> u32 {
        s.chars().count() as u32
    }

    #[test]
    fn keeps_everything_when_it_fits() {
        let msgs = vec![m(Role::System, 10), m(Role::User, 10), m(Role::Assistant, 10), m(Role::User, 10)];
        assert_eq!(fit_messages(msgs.clone(), 1000, &count).unwrap(), msgs);
    }

    #[test]
    fn drops_oldest_turns_but_keeps_system_and_last_user() {
        let msgs = vec![
            m(Role::System, 10),
            m(Role::User, 100),
            m(Role::Assistant, 100),
            m(Role::User, 100),
            m(Role::Assistant, 100),
            m(Role::User, 50),
        ];
        let kept = fit_messages(msgs, 200, &count).unwrap();
        assert_eq!(kept.first().unwrap().role, Role::System);
        assert_eq!(kept.last().unwrap(), &m(Role::User, 50));
        assert_ne!(kept[1].role, Role::Assistant, "pas de réponse orpheline en tête");
        assert!(kept.len() < 6);
    }

    #[test]
    fn errors_when_last_message_alone_is_too_long() {
        let msgs = vec![m(Role::System, 5), m(Role::User, 500)];
        assert!(matches!(fit_messages(msgs, 100, &count), Err(OellError::PromptTooLong { .. })));
    }

    #[test]
    fn requires_trailing_user_message() {
        assert!(matches!(
            fit_messages(vec![m(Role::User, 1), m(Role::Assistant, 1)], 100, &count),
            Err(OellError::InvalidArgument(_))
        ));
        assert!(fit_messages(vec![], 100, &count).is_err());
    }

    #[test]
    fn approx_tokens_is_conservative() {
        assert_eq!(approx_tokens(""), 0);
        assert!(approx_tokens("bonjour tout le monde") >= 21 / 4);
        assert_eq!(approx_tokens("日本語"), 3); // 9 octets → 3 tokens (≈ 1 par caractère)
    }

    #[test]
    fn guard_detects_phrase_loop_and_truncates() {
        let mut g = RepetitionGuard::new();
        let mut stopped_at = None;
        let prefix = "Voici la réponse. ";
        g.push(prefix);
        for i in 0..100 {
            if g.push("Je ne sais pas quoi répondre à cela, désolé. ") {
                stopped_at = Some(i);
                break;
            }
        }
        assert!(stopped_at.is_some(), "boucle non détectée");
        assert!(g.tripped());
        let t = g.into_text();
        assert!(t.starts_with(prefix));
        assert!(t.matches("Je ne sais pas quoi répondre").count() <= 2, "texte non tronqué : {t}");
    }

    #[test]
    fn guard_detects_degenerate_single_char_runs() {
        let mut g = RepetitionGuard::new();
        let hit = (0..400).any(|_| g.push("aaaa"));
        assert!(hit);
    }

    #[test]
    fn guard_ignores_normal_varied_text() {
        let mut g = RepetitionGuard::new();
        let sentences: Vec<String> = (0..60)
            .map(|i| format!("Phrase numéro {i} : le sujet {} évolue avec la valeur {}. ", i * 7, i * i))
            .collect();
        assert!(!sentences.iter().any(|s| g.push(s)));
        assert!(!g.tripped());
    }

    #[test]
    fn guard_is_utf8_safe() {
        let mut g = RepetitionGuard::new();
        let hit = (0..300).any(|_| g.push("été 😀 "));
        assert!(hit);
        assert!(std::str::from_utf8(g.into_text().as_bytes()).is_ok());
    }
}
