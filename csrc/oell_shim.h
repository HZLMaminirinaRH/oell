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

/* Taille de oell_model_info côté C++ : Rust la compare à la sienne (garde-fou de disposition). */
size_t oell_model_info_size(void);

void oell_set_log_callback(oell_log_fn fn, void* user);
const char* oell_system_info(void);

/* Charge un GGUF depuis un descripteur de fichier (mmap, sans GPU).
 * PREND POSSESSION de `fd`, même en cas d'échec (il est fermé avec le modèle ou sur erreur). */
oell_model* oell_model_load_fd(int fd, char* err, size_t err_len);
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

#ifdef __cplusplus
}
#endif
#endif /* OELL_SHIM_H */
