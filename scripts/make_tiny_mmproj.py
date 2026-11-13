#!/usr/bin/env python3
"""Génère un minuscule projecteur multimodal « CLIP + MLP » (poids aléatoires) ET une petite image
PNG, pour tester toute la chaîne image (libmtmd : décodage, découpage du prompt, encodage, décodage
dans la KV, génération) avec le mini-modèle texte de `make_tiny_gguf.py`, sans télécharger de vrai
modèle. Les réponses sont du bruit : seul le fonctionnement de la chaîne compte.

Usage        : python3 scripts/make_tiny_mmproj.py [mmproj.gguf] [image.png]
Dépendances  : pip install gguf numpy
La dimension de sortie (64) doit égaler l'embedding du mini-modèle texte.
"""
import struct
import sys
import zlib

import numpy as np
import gguf

OUT = sys.argv[1] if len(sys.argv) > 1 else "tiny-mmproj.gguf"
PNG = sys.argv[2] if len(sys.argv) > 2 else None

IMAGE_SIZE, PATCH = 32, 8
N_PATCHES = (IMAGE_SIZE // PATCH) ** 2          # 16 jetons d'image
N_EMBD, N_HEAD, N_FF, N_LAYER = 32, 2, 64, 2
N_TEXT_EMBD = 64                                # = embedding du mini-modèle texte

w = gguf.GGUFWriter(OUT, "clip")
w.add_name("oell-tiny-mmproj")
w.add_string("clip.projector_type", "mlp")
w.add_bool("clip.has_vision_encoder", True)
w.add_bool("clip.use_gelu", True)
w.add_uint32("clip.vision.image_size", IMAGE_SIZE)
w.add_uint32("clip.vision.patch_size", PATCH)
w.add_uint32("clip.vision.embedding_length", N_EMBD)
w.add_uint32("clip.vision.feed_forward_length", N_FF)
w.add_uint32("clip.vision.block_count", N_LAYER)
w.add_uint32("clip.vision.projection_dim", N_TEXT_EMBD)
w.add_uint32("clip.vision.attention.head_count", N_HEAD)
w.add_float32("clip.vision.attention.layer_norm_epsilon", 1e-5)
w.add_array("clip.vision.image_mean", [0.5, 0.5, 0.5])
w.add_array("clip.vision.image_std", [0.5, 0.5, 0.5])

rng = np.random.default_rng(4321)


def mat(rows, cols):
    return (rng.standard_normal((rows, cols)) * 0.05).astype(np.float32)


def vec(n, value=0.0):
    return np.full(n, value, dtype=np.float32)


# embeddings : noyau de convolution en F16 (comme les vrais projecteurs), le reste en F32
w.add_tensor("v.patch_embd.weight", (rng.standard_normal((N_EMBD, 3, PATCH, PATCH)) * 0.05).astype(np.float16))
w.add_tensor("v.class_embd", (rng.standard_normal(N_EMBD) * 0.05).astype(np.float32))
w.add_tensor("v.position_embd.weight", mat(N_PATCHES + 1, N_EMBD))
w.add_tensor("v.pre_ln.weight", vec(N_EMBD, 1.0))
w.add_tensor("v.pre_ln.bias", vec(N_EMBD))
for i in range(N_LAYER):
    b = f"v.blk.{i}"
    for ln in ("ln1", "ln2"):
        w.add_tensor(f"{b}.{ln}.weight", vec(N_EMBD, 1.0))
        w.add_tensor(f"{b}.{ln}.bias", vec(N_EMBD))
    for name in ("attn_q", "attn_k", "attn_v", "attn_out"):
        w.add_tensor(f"{b}.{name}.weight", mat(N_EMBD, N_EMBD))
        w.add_tensor(f"{b}.{name}.bias", vec(N_EMBD))
    w.add_tensor(f"{b}.ffn_up.weight", mat(N_FF, N_EMBD))
    w.add_tensor(f"{b}.ffn_up.bias", vec(N_FF))
    w.add_tensor(f"{b}.ffn_down.weight", mat(N_EMBD, N_FF))
    w.add_tensor(f"{b}.ffn_down.bias", vec(N_EMBD))
w.add_tensor("v.post_ln.weight", vec(N_EMBD, 1.0))
w.add_tensor("v.post_ln.bias", vec(N_EMBD))
# projecteur MLP vers l'espace du modèle texte
w.add_tensor("mm.0.weight", mat(N_TEXT_EMBD, N_EMBD))
w.add_tensor("mm.0.bias", vec(N_TEXT_EMBD))
w.add_tensor("mm.2.weight", mat(N_TEXT_EMBD, N_TEXT_EMBD))
w.add_tensor("mm.2.bias", vec(N_TEXT_EMBD))

w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
print(f"{OUT} : {N_PATCHES} jetons par image, {N_LAYER} couches, sortie {N_TEXT_EMBD}")

if PNG:
    # petit dégradé 24x24 RVB, encodé à la main (aucune dépendance d'image)
    size = 24
    rows = b"".join(b"\x00" + bytes(c for x in range(size) for c in (x * 10, y * 10, 128)) for y in range(size))

    def chunk(tag, data):
        body = tag + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

    data = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))
    with open(PNG, "wb") as f:
        f.write(data)
    print(f"{PNG} : {len(data)} octets")
