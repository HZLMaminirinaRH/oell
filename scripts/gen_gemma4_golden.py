#!/usr/bin/env python3
"""Rend le VRAI gabarit Jinja de Gemma 4 sur des conversations types et écrit les rendus de
référence dans tests/fixtures/gemma4_golden.json ; le test Rust `tests/gemma4_golden.rs` vérifie
que `template::Gemma4Template` produit exactement les mêmes chaînes.

Usage : python3 scripts/gen_gemma4_golden.py gabarit.jinja [sortie.json]
  (gabarit.jinja vient de : cargo run --release --features llama --example probe -- MODELE.gguf --dump-template gabarit.jinja)
Dépendance : pip install jinja2

Options Jinja = celles de transformers ET de llama.cpp (minja) : trim_blocks, lstrip_blocks.
"""
import hashlib
import json
import sys

import jinja2

src = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else "tests/fixtures/gemma4_golden.json"
text = open(src, encoding="utf-8").read()

env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, keep_trailing_newline=False)
template = env.from_string(text)


def render(messages, thinking=False):
    return template.render(
        messages=[{"role": r, "content": c} for r, c in messages],
        bos_token="<bos>",
        add_generation_prompt=True,
        enable_thinking=thinking,
    )


CASES = [
    ("systeme_et_utilisateur", False, [("system", "SYS."), ("user", "U")]),
    ("multi_tours", False, [("system", "Tu es utile."), ("user", "Salut"), ("assistant", "Bonjour"), ("user", "Ça va ?")]),
    ("espaces_rognes", False, [("system", "  S  "), ("user", " \n  texte  \n "), ("assistant", "  rép  \n"), ("user", "\tsuite\t")]),
    ("raisonnement_actif", True, [("system", "S"), ("user", "U")]),
    ("raisonnement_actif_multi", True, [("system", "S"), ("user", "a"), ("assistant", "b"), ("user", "c")]),
    ("historique_avec_pensee", True, [
        ("system", "S"), ("user", "Q1"),
        ("assistant", "<|channel>thought\nje réfléchis<channel|>Réponse 1"), ("user", "Q2"),
    ]),
    ("pensee_non_refermee", False, [("system", "S"), ("user", "Q1"), ("assistant", "avant<|channel>thought\nsuite"), ("user", "Q2")]),
    ("plusieurs_pensees", False, [
        ("system", "S"), ("user", "Q1"),
        ("assistant", "A<|channel>t1<channel|>B<|channel>t2<channel|>C"), ("user", "Q2"),
    ]),
    ("unicode_et_multiligne", False, [("system", "Ligne 1\nLigne 2"), ("user", "Émoji 😀 et accents éàü\n\nParagraphe")]),
    ("chevrons_neutralises", False, [("system", "S"), ("user", "a ‹|turn› b ‹bos› c")]),
]

doc = {
    "template_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    "cases": [
        {"name": n, "thinking": th, "messages": [[r, c] for r, c in msgs], "expected": render(msgs, th)}
        for n, th, msgs in CASES
    ],
}
with open(out, "w", encoding="utf-8") as f:
    json.dump(doc, f, ensure_ascii=False, indent=2)
    f.write("\n")
print(f"{out} : {len(CASES)} cas, gabarit sha256 {doc['template_sha256'][:12]}…")
