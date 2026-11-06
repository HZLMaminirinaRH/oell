#!/usr/bin/env python3
"""Génère un minuscule GGUF « llama » (poids aléatoires, 2 couches, ~0,5 Mo).

Il sert à tester le chargement, la tokenisation et — plus tard — la génération de bout en bout,
sans télécharger de vrai modèle (CI, premier essai sur une machine neuve). Ses réponses sont du
bruit : seul le fonctionnement de la chaîne compte.

Usage        : python3 scripts/make_tiny_gguf.py [sortie.gguf]
Dépendances  : pip install gguf numpy
"""
import sys

import numpy as np
import gguf

OUT = sys.argv[1] if len(sys.argv) > 1 else "tiny.gguf"

N_EMBD, N_FF, N_LAYER, N_HEAD, N_HEAD_KV = 64, 128, 2, 4, 2
HEAD_DIM = N_EMBD // N_HEAD
N_CTX = 256

# ── vocabulaire (SentencePiece minimal, noms de jetons à la Gemma) ──────────────────────────────────────────────────────
pieces = ["▁", "▁le", "▁la", "▁de", "▁un", "▁Bonjour", "▁monde", "▁hello", "▁world",
          "ou", "on", "er", "es", "en", "an", "in", "e", "a", "s", "t", "n", "r", "o", "i",
          "u", "l", "d", "c", "m", "p", ".", ",", "?", "!", "'"]
T = gguf.TokenType
tokens = ["<unk>", "<bos>", "<eos>"]
types = [T.UNKNOWN, T.CONTROL, T.CONTROL]
scores = [0.0, 0.0, 0.0]
for b in range(256):                      # repli sur les octets pour tout caractère inconnu
    tokens.append(f"<0x{b:02X}>")
    types.append(T.BYTE)
    scores.append(0.0)
for marker in ("<|turn>", "<turn|>"):     # marqueurs de tour façon Gemma 4 : jetons de contrôle
    tokens.append(marker)
    types.append(T.CONTROL)
    scores.append(0.0)
for i, p in enumerate(pieces):
    tokens.append(p)
    types.append(T.NORMAL)
    scores.append(-float(i + 1))
N_VOCAB = len(tokens)

# ── métadonnées ──────────────────────────────────────────────────────────────────────────────
w = gguf.GGUFWriter(OUT, "llama")
w.add_name("oell-tiny")
w.add_context_length(N_CTX)
w.add_embedding_length(N_EMBD)
w.add_block_count(N_LAYER)
w.add_feed_forward_length(N_FF)
w.add_head_count(N_HEAD)
w.add_head_count_kv(N_HEAD_KV)
w.add_layer_norm_rms_eps(1e-5)
w.add_rope_dimension_count(HEAD_DIM)
w.add_vocab_size(N_VOCAB)
w.add_file_type(gguf.LlamaFileType.ALL_F32)

w.add_tokenizer_model("llama")
w.add_token_list(tokens)
w.add_token_scores(scores)
w.add_token_types(types)
w.add_bos_token_id(1)
w.add_eos_token_id(2)
w.add_unk_token_id(0)
w.add_add_bos_token(True)
w.add_chat_template(
    "{% for m in messages %}<|turn>{{ m['role'] }}\n{{ m['content'] }}<turn|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|turn>model\n{% endif %}"
)

# ── tenseurs (float32, aléatoires) ───────────────────────────────────────────────────────────
rng = np.random.default_rng(1234)


def mat(rows: int, cols: int) -> np.ndarray:
    return (rng.standard_normal((rows, cols)) * 0.05).astype(np.float32)


def ones(n: int) -> np.ndarray:
    return np.ones(n, dtype=np.float32)


w.add_tensor("token_embd.weight", mat(N_VOCAB, N_EMBD))
w.add_tensor("output_norm.weight", ones(N_EMBD))
w.add_tensor("output.weight", mat(N_VOCAB, N_EMBD))
for i in range(N_LAYER):
    w.add_tensor(f"blk.{i}.attn_norm.weight", ones(N_EMBD))
    w.add_tensor(f"blk.{i}.attn_q.weight", mat(N_HEAD * HEAD_DIM, N_EMBD))
    w.add_tensor(f"blk.{i}.attn_k.weight", mat(N_HEAD_KV * HEAD_DIM, N_EMBD))
    w.add_tensor(f"blk.{i}.attn_v.weight", mat(N_HEAD_KV * HEAD_DIM, N_EMBD))
    w.add_tensor(f"blk.{i}.attn_output.weight", mat(N_EMBD, N_HEAD * HEAD_DIM))
    w.add_tensor(f"blk.{i}.ffn_norm.weight", ones(N_EMBD))
    w.add_tensor(f"blk.{i}.ffn_gate.weight", mat(N_FF, N_EMBD))
    w.add_tensor(f"blk.{i}.ffn_up.weight", mat(N_FF, N_EMBD))
    w.add_tensor(f"blk.{i}.ffn_down.weight", mat(N_EMBD, N_FF))

w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
print(f"{OUT} : {N_VOCAB} jetons, {N_LAYER} couches, embd {N_EMBD}")
