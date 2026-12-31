// Coquille entre Rust et llama.cpp — voir oell_shim.h.
// Écrite contre le commit épinglé (third_party/LLAMA_CPP_COMMIT). Si l'API de llama.cpp change,
// c'est ICI, et seulement ici, qu'on adapte.
#include "ggml-cpu.h"
#include "oell_shim.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <exception>
#include <mutex>
#include <new>
#include <string>
#include <string_view>
#include <vector>

#include <unistd.h>

#include "llama.h"
#include "mtmd-helper.h"
#include "mtmd.h"

struct oell_model {
    llama_model* model = nullptr;
    FILE* file = nullptr;  // possède le fd du GGUF ; fermé avec le modèle
};

struct oell_ctx {
    llama_context* ctx = nullptr;
    const oell_model* owner = nullptr;
    int32_t n_ctx = 0;
    int32_t n_batch = 0;
    std::vector<llama_token> cached;  // jetons présents dans la KV (séquence 0), dans l'ordre
    llama_token ch_open = LLAMA_TOKEN_NULL;   // <|channel>  (début de bloc de raisonnement)
    llama_token ch_close = LLAMA_TOKEN_NULL;  // <channel|>  (fin)
    oell_cancel_fn cancel_fn = nullptr;       // lu par le callback d'abandon de ggml
    void* cancel_user = nullptr;
    bool kv_media = false;  // la KV vient d'un tour avec image : `cached` ne la décrit pas
    ggml_threadpool* pool = nullptr;  // pool à attente réglée en service ; nul = pool implicite de ggml
    int32_t pool_threads = 0;
    // Tous les pools créés, gardés jusqu'à la fin du contexte : ggml retient l'ancien et le met en pause au
    // calcul suivant, le libérer plus tôt faisait verrouiller un mutex détruit (SIGABRT sur Android).
    struct pooled {
        ggml_threadpool* pool;
        int32_t poll;
        int32_t threads;
    };
    std::vector<pooled> pools;
    const int32_t* tier = nullptr;  // palier thermique écrit par l'application
    int32_t gear_threads[4] = {0, 0, 0, 0};
    int32_t gear_polls[4] = {0, 0, 0, 0};
    int32_t gear = 0;        // palier appliqué
    int32_t pool_poll = -1;  // attente du pool attaché
};

struct oell_vision {
    mtmd_context* mctx = nullptr;
    const oell_model* owner = nullptr;
    int32_t image_tokens = 0;  // plafond de jetons par image
};

namespace {

oell_log_fn g_log = nullptr;
void* g_log_user = nullptr;
std::once_flag g_backend_once;

void init_backend_once() {
    std::call_once(g_backend_once, [] { llama_backend_init(); });
}

void set_err(char* err, size_t err_len, const char* msg) {
    if (err != nullptr && err_len > 0) {
        std::snprintf(err, err_len, "%s", msg != nullptr ? msg : "erreur inconnue");
    }
}

void log_trampoline(ggml_log_level level, const char* text, void* /*user*/) {
    oell_log_fn fn = g_log;
    if (fn == nullptr || text == nullptr) {
        return;
    }
    int lv = 1;
    switch (level) {
        case GGML_LOG_LEVEL_DEBUG: lv = 0; break;
        case GGML_LOG_LEVEL_WARN: lv = 2; break;
        case GGML_LOG_LEVEL_ERROR: lv = 3; break;
        default: lv = 1; break;  // INFO, CONT, NONE
    }
    fn(lv, text, g_log_user);
}

int kind_of(int attr) {
    if (attr & LLAMA_TOKEN_ATTR_CONTROL) return OELL_TOKEN_CONTROL;
    if (attr & LLAMA_TOKEN_ATTR_USER_DEFINED) return OELL_TOKEN_USER_DEFINED;
    if (attr & LLAMA_TOKEN_ATTR_NORMAL) return OELL_TOKEN_NORMAL;
    return OELL_TOKEN_OTHER;
}

}  // namespace

namespace {

void set_errf(char* err, size_t err_len, const char* fmt, int a, int b = 0) {
    if (err != nullptr && err_len > 0) {
        std::snprintf(err, err_len, fmt, a, b);
    }
}

bool abort_cb(void* data) {
    const auto* c = static_cast<const oell_ctx*>(data);
    return c != nullptr && c->cancel_fn != nullptr && c->cancel_fn(c->cancel_user) != 0;
}

// Identifiant d'un jeton spécial s'il s'écrit en UN seul jeton, sinon LLAMA_TOKEN_NULL.
llama_token single_special(const llama_vocab* v, const char* text) {
    llama_token t[4];
    const int32_t n = llama_tokenize(v, text, static_cast<int32_t>(std::strlen(text)), t, 4, false, true);
    if (n == 1) {
        const int attr = static_cast<int>(llama_vocab_get_attr(v, t[0]));
        if (attr & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED)) {
            return t[0];
        }
    }
    return LLAMA_TOKEN_NULL;
}

void reset_kv(oell_ctx* c) {
    llama_memory_clear(llama_get_memory(c->ctx), true);
    c->cached.clear();
    c->kv_media = false;
}

// Branche le rappel d'annulation le temps d'un appel et le retire quoi qu'il arrive
// (le pointeur `user` vit sur la pile de l'appelant).
struct CancelScope {
    oell_ctx* c;
    CancelScope(oell_ctx* ctx, oell_cancel_fn fn, void* user) : c(ctx) {
        c->cancel_fn = fn;
        c->cancel_user = user;
    }
    ~CancelScope() {
        c->cancel_fn = nullptr;
        c->cancel_user = nullptr;
    }
};

struct SamplerGuard {
    llama_sampler* s;
    ~SamplerGuard() {
        if (s != nullptr) {
            llama_sampler_free(s);
        }
    }
};

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace


namespace {

// Échantillonneur + boucle de génération, communs au texte seul et aux tours avec image.
// La KV contient déjà le prompt (n_kv positions) et des logits frais.
// `penalty_seed` : fin du prompt, que la pénalité de répétition doit voir. `track_cached` : suivre
// les jetons décodés dans `c->cached` (texte seul) ; pour un tour avec image, la KV n'est pas décrite
// par `cached` et `kv_media` force une remise à zéro au tour suivant.
// Applique le palier demandé entre deux calculs. Au palier 0 jamais quitté, rien n'est touché.
void apply_gear(oell_ctx* c) {
    if (c->tier == nullptr) {
        return;
    }
    int32_t t = __atomic_load_n(c->tier, __ATOMIC_RELAXED);
    t = t < 0 ? 0 : (t > 3 ? 3 : t);
    if (t == c->gear) {
        return;
    }
    if (c->pool == nullptr || c->pool_poll != c->gear_polls[t]) {
        if (oell_ctx_set_poll(c, c->gear_polls[t], c->gear_threads[0], nullptr, 0) != 0) {
            return;  // on garde le réglage en cours
        }
    }
    if (oell_ctx_set_threads(c, c->gear_threads[t]) == 0) {
        c->gear = t;
    }
}

int run_generation(oell_ctx* c, const llama_vocab* v, const oell_sampling* s,
                   const std::vector<llama_token>& penalty_seed, int32_t n_kv, int32_t max_new,
                   oell_piece_fn on_piece, void* piece_user, oell_cancel_fn cancelled,
                   void* cancel_user, bool track_cached, oell_gen_result* out, char* err,
                   size_t err_len) {
    const int32_t n_vocab = llama_vocab_n_tokens(v);
    llama_sampler_chain_params sp = llama_sampler_chain_default_params();
    sp.no_perf = true;
    SamplerGuard smpl{llama_sampler_chain_init(sp)};
    const bool penalize = s->repeat_penalty > 1.0f;
    if (penalize) {
        llama_sampler_chain_add(smpl.s, llama_sampler_init_penalties(n_vocab, 64, s->repeat_penalty, 0.0f, 0.0f));
    }
    if (s->temperature <= 0.0f) {
        llama_sampler_chain_add(smpl.s, llama_sampler_init_greedy());
    } else {
        if (s->top_k > 0) {
            llama_sampler_chain_add(smpl.s, llama_sampler_init_top_k(s->top_k));
        }
        if (s->top_p > 0.0f && s->top_p < 1.0f) {
            llama_sampler_chain_add(smpl.s, llama_sampler_init_top_p(s->top_p, 1));
        }
        llama_sampler_chain_add(smpl.s, llama_sampler_init_min_p(0.05f, 1));
        llama_sampler_chain_add(smpl.s, llama_sampler_init_temp(s->temperature));
        llama_sampler_chain_add(smpl.s, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
    }
    if (penalize) {  // la pénalité doit voir la fin du prompt, pas seulement la réponse
        const size_t from = penalty_seed.size() > 64 ? penalty_seed.size() - 64 : 0;
        for (size_t i = from; i < penalty_seed.size(); ++i) {
            llama_sampler_accept(smpl.s, penalty_seed[i]);
        }
    }

    const auto t_dec = std::chrono::steady_clock::now();
    int32_t generated = 0;
    int32_t stop = OELL_STOP_MAX;
    bool in_channel = false;
    std::string piece(256, '\0');
    const bool can_suppress = s->suppress_channel != 0 && c->ch_open != LLAMA_TOKEN_NULL && c->ch_close != LLAMA_TOKEN_NULL;
    for (;;) {
        if (generated >= max_new) {
            stop = OELL_STOP_MAX;
            break;
        }
        if (cancelled != nullptr && cancelled(cancel_user) != 0) {
            stop = OELL_STOP_CANCEL;
            break;
        }
        const llama_token tok = llama_sampler_sample(smpl.s, c->ctx, -1);
        if (llama_vocab_is_eog(v, tok)) {
            stop = OELL_STOP_EOG;
            break;
        }
        ++generated;
        bool emit = true;
        if (can_suppress) {
            if (tok == c->ch_open) {
                in_channel = true;
                emit = false;
            } else if (tok == c->ch_close) {
                in_channel = false;
                emit = false;
            } else if (in_channel) {
                emit = false;
            }
        }
        if (emit && on_piece != nullptr) {
            int32_t len = llama_token_to_piece(v, tok, &piece[0], static_cast<int32_t>(piece.size()), 0, s->render_special != 0);
            if (len < 0) {
                piece.resize(static_cast<size_t>(-len));
                len = llama_token_to_piece(v, tok, &piece[0], static_cast<int32_t>(piece.size()), 0, s->render_special != 0);
            }
            if (len > 0 && on_piece(piece.data(), static_cast<size_t>(len), piece_user) != 0) {
                stop = OELL_STOP_CALLBACK;  // le jeton n'est pas décodé : la KV reste cohérente
                break;
            }
        }
        if (n_kv >= c->n_ctx) {
            stop = OELL_STOP_CTX_FULL;
            break;
        }
        llama_token next = tok;
        apply_gear(c);
        const int32_t r = llama_decode(c->ctx, llama_batch_get_one(&next, 1));
        if (r == 2) {
            reset_kv(c);
            stop = OELL_STOP_CANCEL;
            break;
        }
        if (r != 0) {
            reset_kv(c);
            set_errf(err, err_len, "llama_decode a échoué pendant la génération (code %d)", r);
            return -1;
        }
        ++n_kv;
        if (track_cached) {
            c->cached.push_back(tok);
        }
    }
    out->decode_ms = ms_since(t_dec);
    out->generated_tokens = generated;
    out->stop = stop;
    return 0;
}

struct ChunksGuard {
    mtmd_input_chunks* p;
    ~ChunksGuard() {
        if (p != nullptr) {
            mtmd_input_chunks_free(p);
        }
    }
};

struct BitmapsGuard {
    std::vector<mtmd_bitmap*> v;
    ~BitmapsGuard() {
        for (mtmd_bitmap* b : v) {
            if (b != nullptr) {
                mtmd_bitmap_free(b);
            }
        }
    }
};

}  // namespace

extern "C" {

void oell_struct_sizes(size_t out[5]) {
    out[0] = sizeof(oell_model_info);
    out[1] = sizeof(oell_load_options);
    out[2] = sizeof(oell_sampling);
    out[3] = sizeof(oell_gen_result);
    out[4] = sizeof(oell_image);
}

void oell_set_log_callback(oell_log_fn fn, void* user) {
    g_log = fn;
    g_log_user = user;
    llama_log_set(log_trampoline, nullptr);
    mtmd_helper_log_set(log_trampoline, nullptr);
}

const char* oell_system_info(void) {
    try {
        init_backend_once();
        return llama_print_system_info();
    } catch (...) {
        return "";
    }
}

oell_model* oell_model_load_fd(int fd, const oell_load_options* opts, char* err, size_t err_len) {
    if (fd < 0) {
        set_err(err, err_len, "descripteur de fichier invalide");
        return nullptr;
    }
    FILE* f = fdopen(fd, "rb");  // à partir d'ici, fclose(f) ferme aussi fd
    if (f == nullptr) {
        const int e = errno;
        close(fd);
        set_err(err, err_len, std::strerror(e));
        return nullptr;
    }
    try {
        init_backend_once();
        if (fseeko(f, 0, SEEK_SET) != 0) {
            set_err(err, err_len, "le descripteur n'est pas repositionnable (mmap impossible)");
            fclose(f);
            return nullptr;
        }
        llama_model_params p = llama_model_default_params();
        p.n_gpu_layers = 0;                    // CPU seulement
        p.load_mode = LLAMA_LOAD_MODE_MMAP;    // poids mappés en lecture seule, pas de mlock
        if (opts != nullptr) {
            p.lazy_mode = opts->lazy <= 0 ? LLAMA_LAZY_MODE_OFF
                          : opts->lazy == 1 ? LLAMA_LAZY_MODE_AUTO
                                            : LLAMA_LAZY_MODE_ON;
            p.use_extra_bufts = opts->repack != 0;
        }
        llama_model* m = llama_model_load_from_file_ptr(f, p);
        if (m == nullptr) {
            set_err(err, err_len,
                    "llama.cpp n'a pas pu charger ce GGUF (fichier tronqué, architecture inconnue "
                    "de cette version, ou mémoire insuffisante)");
            fclose(f);
            return nullptr;
        }
        oell_model* h = new (std::nothrow) oell_model();
        if (h == nullptr) {
            llama_model_free(m);
            fclose(f);
            set_err(err, err_len, "mémoire insuffisante");
            return nullptr;
        }
        h->model = m;
        h->file = f;  // gardé ouvert tant que le modèle vit
        return h;
    } catch (const std::exception& e) {
        set_err(err, err_len, e.what());
    } catch (...) {
        set_err(err, err_len, "exception C++ inconnue");
    }
    fclose(f);
    return nullptr;
}

void oell_model_free(oell_model* h) {
    if (h == nullptr) {
        return;
    }
    try {
        if (h->model != nullptr) {
            llama_model_free(h->model);
        }
    } catch (...) {
    }
    if (h->file != nullptr) {
        fclose(h->file);
    }
    delete h;
}

int oell_model_info_get(const oell_model* h, oell_model_info* out) {
    if (h == nullptr || h->model == nullptr || out == nullptr) {
        return -1;
    }
    try {
        std::memset(out, 0, sizeof(*out));
        const llama_model* m = h->model;
        const llama_vocab* v = llama_model_get_vocab(m);
        out->n_layer = llama_model_n_layer(m);
        out->n_embd = llama_model_n_embd(m);
        out->n_head_kv = llama_model_n_head_kv(m);
        out->n_ctx_train = llama_model_n_ctx_train(m);
        out->n_swa = llama_model_n_swa(m);
        out->n_vocab = llama_vocab_n_tokens(v);
        out->bos = llama_vocab_bos(v);
        out->eos = llama_vocab_eos(v);
        out->eot = llama_vocab_eot(v);
        out->has_chat_template = llama_model_chat_template(m, nullptr) != nullptr ? 1 : 0;
        out->tensors_bytes = llama_model_size(m);
        out->n_params = llama_model_n_params(m);
        llama_model_desc(m, out->desc, sizeof(out->desc));
        for (int32_t t = 0; t < out->n_vocab; ++t) {
            const int a = static_cast<int>(llama_vocab_get_attr(v, t));
            if (a & LLAMA_TOKEN_ATTR_CONTROL) {
                ++out->n_control;
            } else if (a & LLAMA_TOKEN_ATTR_USER_DEFINED) {
                ++out->n_user_defined;
            }
        }
        return 0;
    } catch (...) {
        return -1;
    }
}

int32_t oell_chat_template(const oell_model* h, char* buf, size_t cap) {
    if (h == nullptr || h->model == nullptr) {
        return -1;
    }
    try {
        const char* t = llama_model_chat_template(h->model, nullptr);
        if (t == nullptr) {
            return -1;
        }
        const size_t n = std::strlen(t);
        if (buf != nullptr && cap > 0) {
            const size_t c = n < cap - 1 ? n : cap - 1;
            std::memcpy(buf, t, c);
            buf[c] = '\0';
        }
        return static_cast<int32_t>(n);
    } catch (...) {
        return -1;
    }
}

int32_t oell_tokenize(const oell_model* h, const char* text, size_t len, bool add_special,
                      bool parse_special, int32_t* out, int32_t cap) {
    if (h == nullptr || h->model == nullptr || (text == nullptr && len > 0) ||
        len > static_cast<size_t>(INT32_MAX)) {
        return INT32_MIN;
    }
    try {
        const llama_vocab* v = llama_model_get_vocab(h->model);
        return llama_tokenize(v, text != nullptr ? text : "", static_cast<int32_t>(len), out, cap,
                              add_special, parse_special);
    } catch (...) {
        return INT32_MIN;
    }
}

int32_t oell_token_piece(const oell_model* h, int32_t token, char* buf, int32_t cap, bool special,
                         int32_t* kind) {
    if (h == nullptr || h->model == nullptr) {
        return INT32_MIN;
    }
    try {
        const llama_vocab* v = llama_model_get_vocab(h->model);
        if (token < 0 || token >= llama_vocab_n_tokens(v)) {
            return INT32_MIN;
        }
        if (kind != nullptr) {
            *kind = kind_of(static_cast<int>(llama_vocab_get_attr(v, token)));
        }
        return llama_token_to_piece(v, token, buf, cap, /*lstrip=*/0, special);
    } catch (...) {
        return INT32_MIN;
    }
}


// ───────────── contexte et génération ─────────────

oell_ctx* oell_ctx_new(oell_model* m, int32_t n_ctx, int32_t n_threads, char* err, size_t err_len) {
    if (m == nullptr || m->model == nullptr || n_ctx <= 0 || n_threads <= 0) {
        set_err(err, err_len, "arguments invalides pour la création du contexte");
        return nullptr;
    }
    try {
        llama_context_params p = llama_context_default_params();
        p.n_ctx = static_cast<uint32_t>(n_ctx);
        p.n_batch = std::min<uint32_t>(512, p.n_ctx);
        p.n_ubatch = p.n_batch;
        p.n_threads = n_threads;
        p.n_threads_batch = n_threads;
        p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
        p.type_k = GGML_TYPE_Q8_0;
        p.type_v = GGML_TYPE_Q8_0;
        p.no_perf = true;
        llama_context* ctx = llama_init_from_model(m->model, p);
        if (ctx == nullptr) {
            set_err(err, err_len, "llama.cpp n'a pas pu créer le contexte (mémoire insuffisante ?)");
            return nullptr;
        }
        oell_ctx* c = new (std::nothrow) oell_ctx();
        if (c == nullptr) {
            llama_free(ctx);
            set_err(err, err_len, "mémoire insuffisante");
            return nullptr;
        }
        c->ctx = ctx;
        c->owner = m;
        c->n_ctx = static_cast<int32_t>(llama_n_ctx(ctx));
        c->n_batch = static_cast<int32_t>(p.n_batch);
        const llama_vocab* v = llama_model_get_vocab(m->model);
        c->ch_open = single_special(v, "<|channel>");
        c->ch_close = single_special(v, "<channel|>");
        llama_set_abort_callback(ctx, abort_cb, c);
        return c;
    } catch (const std::exception& e) {
        set_err(err, err_len, e.what());
    } catch (...) {
        set_err(err, err_len, "exception C++ inconnue");
    }
    return nullptr;
}

void oell_ctx_free(oell_ctx* c) {
    if (c == nullptr) {
        return;
    }
    try {
        if (c->ctx != nullptr) {
            llama_free(c->ctx);
        }
        for (const auto& p : c->pools) {  // après le contexte, qui s'en sert
            ggml_threadpool_free(p.pool);
        }
    } catch (...) {
    }
    delete c;
}

int32_t oell_ctx_n_ctx(const oell_ctx* c) { return c != nullptr ? c->n_ctx : 0; }

int oell_ctx_set_threads(oell_ctx* c, int32_t n_threads) {
    if (c == nullptr || c->ctx == nullptr || n_threads <= 0 || (c->pool != nullptr && n_threads > c->pool_threads)) {
        return -1;
    }
    llama_set_n_threads(c->ctx, n_threads, n_threads);
    return 0;
}

int oell_ctx_set_poll(oell_ctx* c, int32_t poll, int32_t n_threads, char* err, size_t err_len) {
    if (c == nullptr || c->ctx == nullptr || poll < 0 || poll > 100 || n_threads <= 0) {
        set_err(err, err_len, "arguments invalides pour le pool de threads");
        return -1;
    }
    try {
        ggml_threadpool* pool = nullptr;
        int32_t size = n_threads;
        for (const auto& known : c->pools) {
            if (known.poll == poll && known.threads >= n_threads) {
                pool = known.pool;
                size = known.threads;
            }
        }
        if (pool == nullptr) {
            ggml_threadpool_params p = ggml_threadpool_params_default(n_threads);
            p.poll = static_cast<uint32_t>(poll);
            c->pools.reserve(c->pools.size() + 1);  // l'ajout ne doit plus pouvoir échouer
            pool = ggml_threadpool_new(&p);
            if (pool == nullptr) {
                set_err(err, err_len, "création du pool de threads impossible");
                return -1;
            }
            c->pools.push_back({pool, poll, n_threads});
        }
        llama_set_n_threads(c->ctx, n_threads, n_threads);
        llama_attach_threadpool(c->ctx, pool, pool);
        c->pool = pool;
        c->pool_threads = size;
        c->pool_poll = poll;
        return 0;
    } catch (const std::exception& e) {
        set_err(err, err_len, e.what());
    } catch (...) {
        set_err(err, err_len, "exception C++ inconnue");
    }
    return -1;
}

void oell_ctx_set_gears(oell_ctx* c, const int32_t* tier, const int32_t* threads, const int32_t* polls) {
    if (c == nullptr) {
        return;
    }
    if (tier == nullptr || threads == nullptr || polls == nullptr) {
        c->tier = nullptr;
        return;
    }
    for (int i = 0; i < 4; ++i) {
        c->gear_threads[i] = threads[i];
        c->gear_polls[i] = polls[i];
    }
    c->tier = tier;
}

void oell_ctx_reset(oell_ctx* c) {
    if (c == nullptr || c->ctx == nullptr) {
        return;
    }
    try {
        reset_kv(c);
    } catch (...) {
    }
}

int oell_warmup(oell_ctx* c, char* err, size_t err_len) {
    if (c == nullptr || c->ctx == nullptr) {
        set_err(err, err_len, "contexte invalide");
        return -1;
    }
    try {
        const llama_vocab* v = llama_model_get_vocab(c->owner->model);
        llama_token t = llama_vocab_bos(v);
        if (t == LLAMA_TOKEN_NULL) {
            t = 0;
        }
        reset_kv(c);
        const int32_t r = llama_decode(c->ctx, llama_batch_get_one(&t, 1));
        reset_kv(c);
        if (r != 0) {
            set_errf(err, err_len, "le décodage d'échauffement a échoué (code %d)", r);
            return -1;
        }
        return 0;
    } catch (const std::exception& e) {
        set_err(err, err_len, e.what());
    } catch (...) {
        set_err(err, err_len, "exception C++ inconnue");
    }
    return -1;
}

int oell_generate(oell_ctx* c, const char* prompt, size_t prompt_len, int32_t max_new,
                  const oell_sampling* s, oell_piece_fn on_piece, void* piece_user,
                  oell_cancel_fn cancelled, void* cancel_user, oell_gen_result* out, char* err,
                  size_t err_len) {
    if (c == nullptr || c->ctx == nullptr || prompt == nullptr || s == nullptr || out == nullptr ||
        max_new < 0 || prompt_len > static_cast<size_t>(INT32_MAX)) {
        set_err(err, err_len, "arguments invalides pour la génération");
        return -1;
    }
    try {
        std::memset(out, 0, sizeof(*out));
        CancelScope scope(c, cancelled, cancel_user);
        const llama_vocab* v = llama_model_get_vocab(c->owner->model);
        if (c->kv_media) {  // le tour précédent avait une image : sa KV n'est pas réutilisable
            reset_kv(c);
        }

        // 1) tokenisation : BOS ajouté par le vocabulaire, <|turn> & co reconnus comme jetons de
        //    contrôle (le texte de l'utilisateur a déjà été neutralisé côté Rust).
        std::vector<llama_token> tokens(prompt_len + 8);
        int32_t n = llama_tokenize(v, prompt, static_cast<int32_t>(prompt_len), tokens.data(),
                                   static_cast<int32_t>(tokens.size()), true, true);
        if (n < 0 && n != INT32_MIN) {
            tokens.resize(static_cast<size_t>(-n));
            n = llama_tokenize(v, prompt, static_cast<int32_t>(prompt_len), tokens.data(),
                               static_cast<int32_t>(tokens.size()), true, true);
        }
        if (n <= 0) {
            set_err(err, err_len, "tokenisation du prompt impossible");
            return -1;
        }
        tokens.resize(static_cast<size_t>(n));
        if (n >= c->n_ctx) {
            set_errf(err, err_len, "prompt trop long : %d jetons pour un contexte de %d", n, c->n_ctx);
            return -1;
        }
        out->prompt_tokens = n;

        // 2) préfixe commun avec ce que la KV contient déjà : on ne décode que le reste.
        size_t common = 0;
        const size_t lim = std::min(c->cached.size(), tokens.size());
        while (common < lim && c->cached[common] == tokens[common]) {
            ++common;
        }
        if (common == tokens.size()) {
            --common;  // au moins un jeton à décoder, pour obtenir des logits frais
        }
        if (common < c->cached.size()) {
            // Retour en arrière partiel ; un cache SWA peut le refuser : on repart alors de zéro.
            if (common == 0 || !llama_memory_seq_rm(llama_get_memory(c->ctx), 0, static_cast<llama_pos>(common), -1)) {
                reset_kv(c);
                common = 0;
            } else {
                c->cached.resize(common);
            }
        }
        out->reused_tokens = static_cast<int32_t>(common);

        // 3) prompt par morceaux, annulable entre deux morceaux ET pendant le calcul.
        const auto t_pre = std::chrono::steady_clock::now();
        for (size_t i = common; i < tokens.size();) {
            if (cancelled != nullptr && cancelled(cancel_user) != 0) {
                out->stop = OELL_STOP_CANCEL;
                out->prefill_ms = ms_since(t_pre);
                return 0;  // la KV ne contient que des morceaux entièrement décodés : cohérente
            }
            const int32_t m = static_cast<int32_t>(std::min<size_t>(static_cast<size_t>(c->n_batch), tokens.size() - i));
            apply_gear(c);
            const int32_t r = llama_decode(c->ctx, llama_batch_get_one(tokens.data() + i, m));
            if (r == 2) {  // calcul interrompu : état partiel, on repart de zéro
                reset_kv(c);
                out->stop = OELL_STOP_CANCEL;
                out->prefill_ms = ms_since(t_pre);
                return 0;
            }
            if (r != 0) {
                reset_kv(c);
                set_errf(err, err_len, "llama_decode a échoué pendant le prompt (code %d)", r);
                return -1;
            }
            c->cached.insert(c->cached.end(), tokens.begin() + static_cast<std::ptrdiff_t>(i),
                             tokens.begin() + static_cast<std::ptrdiff_t>(i) + m);
            i += static_cast<size_t>(m);
        }
        out->prefill_ms = ms_since(t_pre);

        // 4) génération.
        return run_generation(c, v, s, tokens, n, max_new, on_piece, piece_user, cancelled, cancel_user,
                              /*track_cached=*/true, out, err, err_len);
    } catch (const std::exception& e) {
        set_err(err, err_len, e.what());
    } catch (...) {
        set_err(err, err_len, "exception C++ inconnue");
    }
    return -1;
}

// ───────────── vision ─────────────

oell_vision* oell_vision_load(oell_model* m, const char* mmproj_path, int32_t n_threads,
                              int32_t image_max_tokens, char* err, size_t err_len) {
    if (m == nullptr || m->model == nullptr || mmproj_path == nullptr || n_threads <= 0) {
        set_err(err, err_len, "arguments invalides pour le chargement du projecteur");
        return nullptr;
    }
    try {
        mtmd_context_params p = mtmd_context_params_default();
        p.use_gpu = false;
        p.print_timings = false;
        p.warmup = false;  // pas de passe à blanc : elle allouerait les tampons de calcul d'avance
        p.n_threads = n_threads;
        if (image_max_tokens > 0) {
            p.image_max_tokens = image_max_tokens;
        }
        mtmd_context* mctx = mtmd_init_from_file(mmproj_path, m->model, p);
        if (mctx == nullptr) {
            set_err(err, err_len,
                    "libmtmd n'a pas pu charger ce projecteur (fichier invalide, ou qui ne correspond "
                    "pas au modèle)");
            return nullptr;
        }
        if (!mtmd_support_vision(mctx)) {
            mtmd_free(mctx);
            set_err(err, err_len, "ce projecteur ne gère pas les images");
            return nullptr;
        }
        oell_vision* vis = new (std::nothrow) oell_vision();
        if (vis == nullptr) {
            mtmd_free(mctx);
            set_err(err, err_len, "mémoire insuffisante");
            return nullptr;
        }
        vis->mctx = mctx;
        vis->owner = m;
        vis->image_tokens = image_max_tokens > 0 ? image_max_tokens : 0;
        return vis;
    } catch (const std::exception& e) {
        set_err(err, err_len, e.what());
    } catch (...) {
        set_err(err, err_len, "exception C++ inconnue");
    }
    return nullptr;
}

void oell_vision_free(oell_vision* v) {
    if (v == nullptr) {
        return;
    }
    try {
        if (v->mctx != nullptr) {
            mtmd_free(v->mctx);
        }
    } catch (...) {
    }
    delete v;
}

int32_t oell_vision_image_tokens(const oell_vision* v) { return v != nullptr ? v->image_tokens : 0; }

int oell_generate_mm(oell_ctx* c, oell_vision* vis, const char* prompt, size_t prompt_len,
                     const oell_image* images, size_t n_images, int32_t max_new,
                     const oell_sampling* s, oell_piece_fn on_piece, void* piece_user,
                     oell_cancel_fn cancelled, void* cancel_user, oell_gen_result* out, char* err,
                     size_t err_len) {
    if (c == nullptr || c->ctx == nullptr || vis == nullptr || vis->mctx == nullptr || prompt == nullptr ||
        images == nullptr || n_images == 0 || s == nullptr || out == nullptr || max_new < 0 ||
        prompt_len > static_cast<size_t>(INT32_MAX)) {
        set_err(err, err_len, "arguments invalides pour la génération avec image");
        return -1;
    }
    try {
        std::memset(out, 0, sizeof(*out));
        CancelScope scope(c, cancelled, cancel_user);
        const llama_vocab* v = llama_model_get_vocab(c->owner->model);

        // 1) un tour avec image repart toujours d'une KV vide : aucun préfixe n'est réutilisable.
        reset_kv(c);
        c->kv_media = true;  // quoi qu'il arrive ensuite, le tour suivant repartira de zéro

        // 2) un marqueur par image : on le vérifie nous-mêmes, car libmtmd répond par un code
        //    différent selon l'endroit où le décalage est détecté (parfois une simple exception).
        {
            const std::string marker = mtmd_default_marker();
            size_t markers = 0;
            for (size_t pos = 0; (pos = std::string_view(prompt, prompt_len).find(marker, pos)) != std::string_view::npos;
                 pos += marker.size()) {
                ++markers;
            }
            if (markers != n_images) {
                set_errf(err, err_len, "le nombre d'images (%d) ne correspond pas au nombre de marqueurs <__media__> du prompt (%d)",
                         static_cast<int>(n_images), static_cast<int>(markers));
                return -1;
            }
        }

        // 3) décodage des images (JPEG, PNG, BMP, GIF ; le WebP exigerait ffmpeg).
        BitmapsGuard bitmaps;
        for (size_t i = 0; i < n_images; ++i) {
            mtmd_helper_bitmap_wrapper w = mtmd_helper_bitmap_init_from_buf(
                vis->mctx, images[i].data, images[i].len, false, mtmd_helper_init_opt_default());
            if (w.bitmap == nullptr) {
                set_errf(err, err_len, "image %d illisible ou format non pris en charge (JPEG, PNG)", static_cast<int>(i + 1));
                return -1;
            }
            bitmaps.v.push_back(w.bitmap);
        }

        // 4) tokenisation : le texte est coupé aux marqueurs <__media__>, chaque marqueur reçoit une image.
        ChunksGuard chunks{mtmd_input_chunks_init()};
        mtmd_input_text txt;
        txt.text = prompt;
        txt.text_len = prompt_len;
        txt.add_special = true;
        txt.parse_special = true;
        const int32_t tr = mtmd_tokenize(vis->mctx, chunks.p, &txt, bitmaps.v.data(), bitmaps.v.size());
        if (tr != 0) {
            set_errf(err, err_len, "préparation de l'image impossible (code %d ; voir le journal de libmtmd)", tr);
            return -1;
        }
        const size_t total = mtmd_helper_get_n_tokens(chunks.p);
        if (total >= static_cast<size_t>(c->n_ctx)) {
            set_errf(err, err_len, "prompt trop long : %d jetons (images comprises) pour un contexte de %d",
                     static_cast<int>(total), c->n_ctx);
            return -1;
        }
        out->prompt_tokens = static_cast<int32_t>(total);

        // 5) encodage des images puis décodage de tous les morceaux dans la KV.
        const auto t_pre = std::chrono::steady_clock::now();
        llama_pos n_past = 0;
        const int32_t er = mtmd_helper_eval_chunks(vis->mctx, c->ctx, chunks.p, 0, 0, c->n_batch, true, &n_past);
        out->prefill_ms = ms_since(t_pre);
        if (er != 0) {
            const bool was_cancelled = cancelled != nullptr && cancelled(cancel_user) != 0;
            reset_kv(c);
            if (was_cancelled) {
                out->stop = OELL_STOP_CANCEL;
                return 0;
            }
            set_errf(err, err_len, "l'évaluation de l'image a échoué (code %d)", er);
            return -1;
        }

        // 6) génération ; la KV n'est plus décrite par `cached` (voir kv_media).
        return run_generation(c, v, s, {}, static_cast<int32_t>(n_past), max_new, on_piece, piece_user,
                              cancelled, cancel_user, /*track_cached=*/false, out, err, err_len);
    } catch (const std::exception& e) {
        set_err(err, err_len, e.what());
    } catch (...) {
        set_err(err, err_len, "exception C++ inconnue");
    }
    return -1;
}

}  // extern "C"
