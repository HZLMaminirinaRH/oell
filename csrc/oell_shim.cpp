// Coquille entre Rust et llama.cpp — voir oell_shim.h.
// Écrite contre le commit épinglé (third_party/LLAMA_CPP_COMMIT). Si l'API de llama.cpp change,
// c'est ICI, et seulement ici, qu'on adapte.
#include "oell_shim.h"

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <exception>
#include <mutex>
#include <new>

#include <unistd.h>

#include "llama.h"

struct oell_model {
    llama_model* model = nullptr;
    FILE* file = nullptr;  // possède le fd du GGUF ; fermé avec le modèle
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

extern "C" {

size_t oell_model_info_size(void) { return sizeof(oell_model_info); }

void oell_set_log_callback(oell_log_fn fn, void* user) {
    g_log = fn;
    g_log_user = user;
    llama_log_set(log_trampoline, nullptr);
}

const char* oell_system_info(void) {
    try {
        init_backend_once();
        return llama_print_system_info();
    } catch (...) {
        return "";
    }
}

oell_model* oell_model_load_fd(int fd, char* err, size_t err_len) {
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

}  // extern "C"
