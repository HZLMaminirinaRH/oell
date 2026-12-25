/* Coquille C entre Rust et llama.cpp.
 *
 * Écrite contre le commit épinglé (third_party/LLAMA_CPP_COMMIT). L'API de llama.cpp bouge
 * souvent : elle est absorbée dans oell_shim.cpp, et Rust ne voit que cette frontière.
 * Aucune exception C++ ne la franchit. Convention : valeur < 0 = erreur ; `err` reçoit un message
 * lisible quand il est fourni.
 */
#ifndef OELL_SHIM_H
#define OELL_SHIM_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct oell_model oell_model;
typedef struct oell_ctx oell_ctx;
typedef struct oell_vision oell_vision;

/* Nature d'un jeton (indépendante des constantes internes de llama.cpp). */
enum {
    OELL_TOKEN_NORMAL = 0,
    OELL_TOKEN_CONTROL = 1,
    OELL_TOKEN_USER_DEFINED = 2,
    OELL_TOKEN_OTHER = 3 /* inconnu, inutilisé, octet… */
};

/* Niveaux : 0 debug, 1 info, 2 warn, 3 error. */
typedef void (*oell_log_fn)(int level, const char* text, void* user);

typedef struct {
    int32_t n_layer;
    int32_t n_embd;
    int32_t n_head_kv;
    int32_t n_ctx_train;
    int32_t n_swa;
    int32_t n_vocab;
    int32_t bos;
    int32_t eos;
    int32_t eot;
    int32_t has_chat_template; /* 1 si tokenizer.chat_template est présent */
    int32_t n_control;         /* jetons de contrôle */
    int32_t n_user_defined;    /* jetons définis par l'utilisateur */
    uint64_t tensors_bytes;    /* taille cumulée des tenseurs */
    uint64_t n_params;
    char desc[128];            /* ex. « gemma4 E4B Q3_K - Medium » */
} oell_model_info;

/* Réglages de chargement des poids. */
typedef struct {
    int32_t lazy;   /* 0 = tout lire d'avance ; 1 = auto (à la demande au-delà de 4 Gio) ;
                       2 = à la demande pour tous les tenseurs que l'architecture marque (Gemma : embeddings par couche) */
    int32_t repack; /* 1 = réempaquetage CPU des poids (défaut de llama.cpp, copie en mémoire anonyme) ; 0 = non */
} oell_load_options;

typedef struct {
    float temperature;
    float top_p;
    int32_t top_k;
    float repeat_penalty;
    int32_t suppress_channel; /* 1 = ne pas émettre les blocs de raisonnement <|channel>…<channel|> */
    int32_t render_special;   /* 1 = écrire aussi le texte des jetons de contrôle (diagnostic) */
} oell_sampling;

enum {
    OELL_STOP_EOG = 0,      /* le modèle a fini son tour */
    OELL_STOP_MAX = 1,      /* nombre maximal de jetons atteint */
    OELL_STOP_CANCEL = 2,   /* annulé par l'appelant */
    OELL_STOP_CALLBACK = 3, /* le rappel de flux a demandé l'arrêt */
    OELL_STOP_CTX_FULL = 4  /* contexte plein */
};

typedef struct {
    int32_t prompt_tokens;    /* jetons du prompt */
    int32_t reused_tokens;    /* dont réutilisés depuis le cache KV (préfixe commun) */
    int32_t generated_tokens; /* jetons générés (fin de tour exclue) */
    int32_t stop;             /* OELL_STOP_* */
    double prefill_ms;
    double decode_ms;
} oell_gen_result;

/* Une image encodée (JPEG, PNG…) en mémoire. */
typedef struct {
    const uint8_t* data;
    size_t len;
} oell_image;

/* Tailles des cinq structures partagées : info, load_options, sampling, gen_result, image.
 * Rust les compare aux siennes (garde-fou de disposition mémoire). */
void oell_struct_sizes(size_t out[5]);

void oell_set_log_callback(oell_log_fn fn, void* user);
const char* oell_system_info(void);

/* Charge un GGUF depuis un descripteur de fichier (mmap, sans GPU). `opts` peut être NULL.
 * PREND POSSESSION de `fd`, même en cas d'échec (il est fermé avec le modèle ou sur erreur). */
oell_model* oell_model_load_fd(int fd, const oell_load_options* opts, char* err, size_t err_len);
void oell_model_free(oell_model* m);

int oell_model_info_get(const oell_model* m, oell_model_info* out);

/* Longueur du gabarit de chat embarqué (sans NUL), copié dans buf (tronqué à cap-1) ; < 0 si absent. */
int32_t oell_chat_template(const oell_model* m, char* buf, size_t cap);

/* Nombre de jetons écrits dans `out` ; -(taille nécessaire) si `cap` est trop petit ; INT32_MIN si erreur. */
int32_t oell_tokenize(const oell_model* m, const char* text, size_t len, bool add_special,
                      bool parse_special, int32_t* out, int32_t cap);

/* Octets du jeton écrits dans buf ; -(taille nécessaire) si trop petit ; INT32_MIN si erreur.
 * `kind` (facultatif) reçoit une valeur OELL_TOKEN_*. */
int32_t oell_token_piece(const oell_model* m, int32_t token, char* buf, int32_t cap, bool special,
                         int32_t* kind);

/* ───────────── contexte et génération ───────────── */

/* Crée un contexte (KV + threads) sur un modèle chargé. Le modèle doit survivre au contexte. */
oell_ctx* oell_ctx_new(oell_model* m, int32_t n_ctx, int32_t n_threads, char* err, size_t err_len);
void oell_ctx_free(oell_ctx* c);
int32_t oell_ctx_n_ctx(const oell_ctx* c); /* taille réellement allouée */

/* Change le nombre de threads sans recréer le contexte (la KV est conservée). 0 si succès, -1 si
 * `n_threads` est invalide ou dépasse la taille du pool attaché par oell_ctx_set_poll. */
int oell_ctx_set_threads(oell_ctx* c, int32_t n_threads);
/* Attache un pool de `n_threads` threads dont l'attente active vaut `poll` (0 = aucune, 100 = maximale ;
 * défaut de ggml : 50) et utilise ces `n_threads`. 0 si succès. */
int oell_ctx_set_poll(oell_ctx* c, int32_t poll, int32_t n_threads, char* err, size_t err_len);

/* Paliers thermiques : avant chaque calcul, le moteur lit `*tier` (0 à 3, écrit par un autre fil) et applique
 * `threads[palier]` et `polls[palier]` (4 entrées chacun). `tier` doit rester valide tant que les générations durent ;
 * NULL = aucun réglage automatique. */
void oell_ctx_set_gears(oell_ctx* c, const int32_t* tier, const int32_t* threads, const int32_t* polls);

/* Vide la KV et le cache de préfixe. */
void oell_ctx_reset(oell_ctx* c);

/* Décode un jeton puis vide la KV : fait résider les poids réellement utilisés. 0 si succès. */
int oell_warmup(oell_ctx* c, char* err, size_t err_len);

/* Rappel de flux : reçoit les octets d'un morceau (peut couper un caractère UTF-8) ; ≠ 0 = arrêter. */
typedef int (*oell_piece_fn)(const char* bytes, size_t len, void* user);
/* Interrogé avant chaque calcul ET pendant (callback d'abandon de ggml) ; ≠ 0 = annuler. */
typedef int (*oell_cancel_fn)(void* user);

/* Génère à partir d'un prompt déjà rendu (BOS ajouté par le vocabulaire, jetons de contrôle reconnus).
 * Réutilise le préfixe commun avec le tour précédent : seuls les jetons nouveaux sont décodés.
 * 0 si succès (voir out->stop), < 0 si erreur. */
int oell_generate(oell_ctx* c, const char* prompt, size_t prompt_len, int32_t max_new,
                  const oell_sampling* sampling, oell_piece_fn on_piece, void* piece_user,
                  oell_cancel_fn cancelled, void* cancel_user, oell_gen_result* out, char* err,
                  size_t err_len);

/* ───────────── vision ───────────── */

/* Charge un projecteur multimodal (mmproj) depuis un CHEMIN (libmtmd n'accepte pas de descripteur).
 * `image_max_tokens` plafonne les jetons par image (≤ taille de micro-lot du contexte, 512 ici) ;
 * 0 = valeur du fichier. Le modèle texte doit survivre au projecteur. */
oell_vision* oell_vision_load(oell_model* m, const char* mmproj_path, int32_t n_threads,
                              int32_t image_max_tokens, char* err, size_t err_len);
void oell_vision_free(oell_vision* v);
int32_t oell_vision_image_tokens(const oell_vision* v); /* plafond de jetons par image */

/* Comme oell_generate, avec des images : le prompt contient un marqueur <__media__> par image, dans
 * l'ordre. Repart toujours d'une KV vide (aucune réutilisation de préfixe pour ce tour, ni pour le
 * suivant). `out->prompt_tokens` compte les jetons d'image ; `prefill_ms` inclut l'encodage. */
int oell_generate_mm(oell_ctx* c, oell_vision* v, const char* prompt, size_t prompt_len,
                     const oell_image* images, size_t n_images, int32_t max_new,
                     const oell_sampling* sampling, oell_piece_fn on_piece, void* piece_user,
                     oell_cancel_fn cancelled, void* cancel_user, oell_gen_result* out, char* err,
                     size_t err_len);

#ifdef __cplusplus
}
#endif
#endif /* OELL_SHIM_H */
