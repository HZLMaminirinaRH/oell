//! Rappel des échanges sortis de la fenêtre de contexte : sans second modèle, on remet sous les yeux du modèle
//! le dernier document que l'utilisateur avait donné et les passages anciens proches de sa question.

use std::collections::{HashMap, HashSet};

use crate::error::OellError;
use crate::inference::{fit_messages, tail_within};
use crate::template::{Message, Role};

/// À partir de cette taille (octets), un message de l'utilisateur est tenu pour un document (code, texte collé).
const DOCUMENT_BYTES: usize = 1000;
const PASSAGE_BYTES: usize = 600;
/// En deçà de cette place libre, plus aucun passage n'est essayé.
const MIN_PASSAGE_TOKENS: u32 = 24;
/// Fin de la réponse précédente toujours gardée à côté d'un document rappelé : c'est à elle que répond un « Oui ».
const LAST_ANSWER_MIN: u32 = 200;

/// Longs mais courants : à eux seuls, ils ne désignent aucun sujet.
const COMMON: &[&str] = &[
    "bonjour",
    "bonsoir",
    "comment",
    "pourquoi",
    "question",
    "réponse",
    "reprenons",
    "explique",
    "expliquer",
    "continue",
    "continuer",
    "précédente",
    "session",
    "discussion",
    "aujourd",
    "quelque",
    "exemple",
    "souhaite",
];

const STOPWORDS: &[&str] = &[
    "les", "des", "une", "que", "qui", "est", "pas", "pour", "dans", "sur", "avec", "par", "plus", "ton", "tes", "mon",
    "mes", "son", "ses", "aux", "ces", "cette", "vous", "nous", "tu", "je", "il", "elle", "and", "the", "moi", "toi",
    "peux", "veux", "comme", "quel", "quelle",
];

fn words(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .map(str::to_lowercase)
        .filter(|w| w.chars().count() >= 3 && !STOPWORDS.contains(&w.as_str()))
        .collect()
}

/// Découpe en passages d'environ [`PASSAGE_BYTES`] octets, aux fins de ligne quand c'est possible.
fn passages(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut current = String::new();
    for line in text.split_inclusive('\n') {
        let mut rest = line;
        while !rest.is_empty() {
            let mut end = rest.len().min(PASSAGE_BYTES);
            while !rest.is_char_boundary(end) {
                end -= 1;
            }
            let (head, tail) = rest.split_at(end);
            if current.len() + head.len() > PASSAGE_BYTES && !current.is_empty() {
                out.push(std::mem::take(&mut current));
            }
            current.push_str(head);
            rest = tail;
        }
    }
    if !current.trim().is_empty() {
        out.push(current);
    }
    out
}

/// Note BM25 de chaque passage pour la requête.
fn scores(passages: &[String], query: &str) -> Vec<f32> {
    let docs: Vec<Vec<String>> = passages.iter().map(|p| words(p)).collect();
    let total = docs.len().max(1) as f32;
    let mean = (docs.iter().map(Vec::len).sum::<usize>() as f32 / total).max(1.0);
    let mut seen: HashMap<&str, f32> = HashMap::new();
    for doc in &docs {
        for word in doc.iter().map(String::as_str).collect::<HashSet<_>>() {
            *seen.entry(word).or_default() += 1.0;
        }
    }
    let terms: HashSet<String> = words(query).into_iter().collect();
    docs.iter()
        .map(|doc| {
            terms
                .iter()
                .map(|term| {
                    let tf = doc.iter().filter(|w| *w == term).count() as f32;
                    let n = seen.get(term.as_str()).copied().unwrap_or(0.0);
                    let idf = (1.0 + (total - n + 0.5) / (n + 0.5)).ln();
                    idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * doc.len() as f32 / mean))
                })
                .sum()
        })
        .collect()
}

/// Les passages les mieux notés qui tiennent dans `room` jetons, rendus dans l'ordre de la conversation.
/// `always` est pris d'office (le début d'un document trop grand : imports, titre).
fn select(all: &[String], query: &str, always: Option<usize>, room: u32, count: &dyn Fn(&str) -> u32) -> String {
    let score = scores(all, query);
    let mut order: Vec<usize> = (0..all.len()).filter(|&i| score[i] > 0.0 && Some(i) != always).collect();
    order.sort_by(|&a, &b| score[b].total_cmp(&score[a]));
    let mut used = 0u32;
    let mut taken: Vec<usize> = always
        .into_iter()
        .chain(order)
        .filter(|&i| {
            // Plein : inutile de faire compter les candidats suivants par le tokeniseur du modèle.
            if used.saturating_add(MIN_PASSAGE_TOKENS) > room {
                return false;
            }
            let next = used.saturating_add(count(&all[i]));
            let fits = next <= room;
            if fits {
                used = next;
            }
            fits
        })
        .collect();
    taken.sort_unstable();
    taken.iter().map(|&i| all[i].trim_end()).collect::<Vec<_>>().join("\n[…]\n")
}

/// Messages (hors système) présents dans `all` et retirés de `kept` : toujours les plus anciens.
fn lost<'a>(all: &'a [Message], kept: &[Message]) -> Vec<&'a Message> {
    let talk = |m: &&Message| m.role != Role::System;
    let gone = all.iter().filter(talk).count() - kept.iter().filter(talk).count();
    all.iter().filter(talk).take(gone).collect()
}

/// Ajoute à `msgs` ce qu'il faut rappeler de `gone`.
fn augment(msgs: &[Message], gone: &[&Message], budget: u32, count: &dyn Fn(&str) -> u32) -> Vec<Message> {
    let mut out = msgs.to_vec();
    let Some((question, earlier)) = msgs.split_last() else { return out };
    // « Approfondis » ne dit rien : la question précédente aide à retrouver le sujet.
    let previous = earlier.iter().rev().find(|m| m.role == Role::User).map_or("", |m| m.content.as_str());
    let query = format!("{} {previous}", question.content);

    let is_document = |m: &Message| m.role == Role::User && m.content.len() >= DOCUMENT_BYTES;
    let still_there = earlier.iter().skip(gone.len()).any(is_document);
    let document = gone.iter().rposition(|m| is_document(m)).filter(|_| !still_there);
    // Entier seulement s'il laisse la place au dernier échange.
    let cost = |m: &Message| count(&m.content).saturating_add(8);
    let answer = earlier.iter().rposition(|m| m.role == Role::Assistant);
    let asked = answer.and_then(|a| earlier[..a].iter().rev().find(|m| m.role == Role::User));
    let asked = asked.filter(|m| !is_document(m)).map_or(0, cost);
    let fixed = msgs.iter().filter(|m| m.role == Role::System).map(cost).sum::<u32>().saturating_add(cost(question));
    let spare_for = |i: usize| budget.saturating_sub(fixed.saturating_add(cost(gone[i])).saturating_add(64));
    let whole = document.filter(|&i| spare_for(i) >= asked.saturating_add(LAST_ANSWER_MIN));

    let mut pool = Vec::new();
    let mut always = None;
    for (i, m) in gone.iter().enumerate() {
        if Some(i) == whole {
            continue;
        }
        if Some(i) == document {
            always = Some(pool.len());
        }
        let who = if m.role == Role::User { "Utilisateur" } else { "Assistant" };
        pool.extend(passages(&m.content).into_iter().map(|p| format!("{who} : {p}")));
    }
    let mut room = budget / 4;
    if let (Some(i), Some(a)) = (whole, answer) {
        let for_answer = spare_for(i).saturating_sub(asked + 8);
        let kept = tail_within(&out[a].content, for_answer, count);
        if kept.len() < out[a].content.len() {
            out[a].content = format!("[…] {kept}");
        }
        room = for_answer.saturating_sub(count(&out[a].content)).min(budget / 8);
    }
    let found = select(&pool, &query, always, room, count);

    if let Some(i) = whole {
        // Dans le message système : ce début de prompt reste identique d'un tour à l'autre.
        let block = format!(
            "Document donné plus tôt par l'utilisateur dans cette conversation :\n<<<\n{}\n>>>",
            gone[i].content.trim()
        );
        match out.iter_mut().find(|m| m.role == Role::System) {
            Some(system) => system.content = format!("{}\n\n{block}", system.content),
            None => out.insert(0, Message { role: Role::System, content: block }),
        }
    }
    if let Some(last) = out.last_mut().filter(|_| !found.is_empty()) {
        last.content = format!(
            "[Extraits d'échanges plus anciens, rappelés pour mémoire]\n{found}\n[Fin des extraits]\n\n{}",
            last.content
        );
    }
    out
}

/// Sépare les échanges dans le journal des conversations passées.
pub const ENTRY_SEPARATOR: char = '\u{1e}';

/// Passages des conversations **précédentes** qui parlent de la question, prêts à la précéder. Vide si rien ne
/// correspond nettement : il faut deux mots communs, ou un nombre, pour qu'un « Bonjour » ne rappelle rien.
pub fn remember(archive: &str, question: &str, room: u32, count: &dyn Fn(&str) -> u32) -> String {
    let terms: HashSet<String> = words(question).into_iter().collect();
    // Tri grossier d'abord : découper et compter les mots d'un million de caractères à chaque question serait lent.
    // Un seul mot suffit quand il est long, inhabituel et peu répandu dans le journal (« rectenna »).
    let entries: Vec<String> = archive.split(ENTRY_SEPARATOR).map(str::to_lowercase).collect();
    let rare: HashSet<String> = terms
        .iter()
        .filter(|t| t.chars().count() >= 7 && !COMMON.contains(&t.as_str()))
        .filter(|t| entries.iter().filter(|e| e.contains(t.as_str())).count() * 4 <= entries.len().max(4))
        .cloned()
        .collect();
    let close: Vec<String> = archive
        .split(ENTRY_SEPARATOR)
        .filter(|entry| {
            let lower = entry.to_lowercase();
            terms.iter().any(|t| lower.contains(t.as_str()))
        })
        .flat_map(passages)
        .filter(|p| {
            let shared: HashSet<String> = words(p).into_iter().filter(|w| terms.contains(w)).collect();
            shared.len() >= 2 || shared.iter().any(|w| w.chars().all(|c| c.is_ascii_digit()) || rare.contains(w))
        })
        .collect();
    let found = select(&close, question, None, room, count);
    if found.is_empty() {
        return found;
    }
    format!(
        "[Souvenirs de conversations précédentes, à utiliser seulement s'ils répondent à la question]\n\
         {found}\n[Fin des souvenirs]\n\n"
    )
}

/// Comme [`fit_messages`], mais ce qui sort de la fenêtre reste retrouvable.
pub fn fit_with_recall(
    msgs: Vec<Message>,
    budget: u32,
    count: &dyn Fn(&str) -> u32,
) -> Result<Vec<Message>, OellError> {
    let mut fitted = fit_messages(msgs.clone(), budget, count)?;
    if fitted.len() == msgs.len() {
        return Ok(fitted);
    }
    // Deux passes : la place prise par le rappel peut faire sortir un tour de plus, qu'il faut alors chercher aussi.
    let mut gone = lost(&msgs, &fitted);
    for _ in 0..2 {
        let augmented = augment(&msgs, &gone, budget, count);
        let Ok(next) = fit_messages(augmented.clone(), budget, count) else { break };
        gone = lost(&msgs, &next);
        fitted = next;
    }
    Ok(fitted)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::approx_tokens;

    fn msg(role: Role, content: &str) -> Message {
        Message { role, content: content.into() }
    }

    fn text(msgs: &[Message]) -> String {
        msgs.iter().map(|m| m.content.as_str()).collect::<Vec<_>>().join("\n")
    }

    fn total(msgs: &[Message]) -> u32 {
        msgs.iter().map(|m| approx_tokens(&m.content) + 8).sum::<u32>() + 8
    }

    fn talk(first: &str, question: &str) -> Vec<Message> {
        let filler = "Explication générale sans rapport. ".repeat(60);
        let mut msgs = vec![msg(Role::System, "Consignes."), msg(Role::User, first), msg(Role::Assistant, "Bien.")];
        for _ in 0..5 {
            msgs.push(msg(Role::User, "Continue le cours."));
            msgs.push(msg(Role::Assistant, &filler));
        }
        msgs.push(msg(Role::User, question));
        msgs
    }

    #[test]
    fn a_forgotten_program_is_given_back_whole() {
        let code = format!("import os\n{}def fin():\n    pass", "x = traitement(image)\n".repeat(150));
        let fitted = fit_with_recall(talk(&code, "Vois-tu autre chose dans mon code ?"), 2500, &approx_tokens).unwrap();
        assert!(fitted[0].content.contains(&code), "code entier dans le message système");
        assert!(total(&fitted) <= 2500);
    }

    #[test]
    fn a_recalled_program_leaves_the_end_of_the_last_answer() {
        let code = "x = traitement(image)\n".repeat(200); // ~1470 jetons
        let mut msgs = talk(&code, "Oui");
        let n = msgs.len();
        msgs[n - 2].content = format!("{}Voulez-vous voir le contraste ?", "Détail. ".repeat(600));
        let fitted = fit_with_recall(msgs, 2500, &approx_tokens).unwrap();
        assert!(fitted[0].content.contains(code.trim()));
        assert!(text(&fitted).contains("Voulez-vous voir le contraste ?"), "{}", text(&fitted));
        assert!(total(&fitted) <= 2500);
    }

    #[test]
    fn an_old_fact_is_found_again_from_the_question() {
        let msgs = talk("Retiens : le numéro de mon dossier est 7429.", "Quel est le numéro de mon dossier ?");
        let fitted = fit_with_recall(msgs, 1500, &approx_tokens).unwrap();
        assert!(fitted.last().unwrap().content.contains("7429"), "{}", text(&fitted));
        assert!(total(&fitted) <= 1500);
    }

    #[test]
    fn a_document_too_big_keeps_its_beginning_and_the_matching_part() {
        let code = format!("import cv2\n{}def calibrer_gamma():\n    pass\n", "valeur = calcul()\n".repeat(500));
        let fitted = fit_with_recall(talk(&code, "Explique calibrer_gamma"), 2000, &approx_tokens).unwrap();
        let all = text(&fitted);
        assert!(all.contains("import cv2") && all.contains("def calibrer_gamma"));
        assert!(total(&fitted) <= 2000);
    }

    #[test]
    fn past_conversations_are_recalled_only_when_they_match() {
        let archive = "Question : mon numéro de dossier est 7429\nRéponse : noté.\u{1e}Question : la photosynthèse\n";
        let ask = |q| remember(archive, q, 500, &approx_tokens);
        let found = ask("Rappelle le numéro de mon dossier");
        assert!(found.contains("7429") && !found.contains("photosynthèse"), "{found}");
        assert_eq!(ask("Bonjour"), "");
        let talk = "Question : ma rectenna\nRéponse : noté.\u{1e}a\u{1e}b\u{1e}c\u{1e}d";
        let again = remember(talk, "Reprenons le sujet de la rectenna", 500, &approx_tokens);
        assert!(again.contains("ma rectenna"), "{again}");
        assert_eq!(ask("Parle-moi du droit"), "");
        assert_eq!(remember(archive, "numéro de dossier", 3, &approx_tokens), "");
    }

    #[test]
    fn nothing_changes_while_everything_fits() {
        let msgs = talk("Bonjour", "Merci");
        assert_eq!(text(&fit_with_recall(msgs.clone(), 100_000, &approx_tokens).unwrap()), text(&msgs));
    }
}
