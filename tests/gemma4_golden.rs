//! Parité avec le VRAI gabarit Jinja de Gemma 4 (celui embarqué dans le GGUF).
//!
//! `tests/fixtures/gemma4_golden.json` contient des rendus produits par ce gabarit (voir
//! `scripts/gen_gemma4_golden.py`). Si le modèle ou llama.cpp change de gabarit, on régénère le
//! fichier et ce test montre exactement ce qui diffère.

use oell_core::template::{Gemma4Template, Message, Role, DEFAULT_SYSTEM};
use serde::Deserialize;

#[derive(Deserialize)]
struct Golden {
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    thinking: bool,
    messages: Vec<(String, String)>,
    expected: String,
}

fn msgs(raw: &[(String, String)]) -> Vec<Message> {
    raw.iter().map(|(r, c)| Message { role: Role::parse(r).expect("rôle"), content: c.clone() }).collect()
}

#[test]
fn rust_template_matches_the_real_gemma4_template() {
    let golden: Golden = serde_json::from_str(include_str!("fixtures/gemma4_golden.json")).expect("golden");
    assert!(golden.cases.len() >= 10);
    for c in &golden.cases {
        let got = Gemma4Template { thinking: c.thinking }.render(&msgs(&c.messages), true);
        assert_eq!(got, c.expected, "cas « {} »", c.name);
    }
}

#[test]
fn missing_system_message_means_the_default_system_prompt() {
    let user = Message { role: Role::User, content: "Salut".into() };
    let explicit = [Message { role: Role::System, content: DEFAULT_SYSTEM.into() }, user.clone()];
    let t = Gemma4Template::default();
    assert_eq!(t.render(std::slice::from_ref(&user), true), t.render(&explicit, true));
    // un message système vide ou blanc compte comme absent
    let blank = [Message { role: Role::System, content: "  \n ".into() }, user];
    assert_eq!(t.render(&blank, true), t.render(&explicit, true));
}
