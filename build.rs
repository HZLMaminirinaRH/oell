//! Script de build. Sans `--features llama` il ne fait rien : le cœur Rust se compile et se teste
//! sans aucune dépendance C++. Avec la feature, il compile llama.cpp (commit épinglé dans
//! `third_party/LLAMA_CPP_COMMIT`) et la coquille `csrc/` en bibliothèques statiques, puis les lie.
//!
//! Variables d'environnement (toutes facultatives) :
//!   LLAMA_CPP_DIR               copie de llama.cpp à utiliser (défaut : third_party/llama.cpp)
//!   OELL_LLAMA_ALLOW_MISMATCH=1 accepte une copie dont le commit diffère du commit épinglé
//!   OELL_GGML_NATIVE=0|1        -march=native (défaut : 1 en compilation native, 0 en croisé)
//!   OELL_GGML_OPENMP=0|1        OpenMP (défaut : 0, pour ne pas dépendre de libomp.so dans l'APK)
//!   OELL_CXX_STDLIB=<nom>       bibliothèque C++ à lier (défaut : c++_static en compilation croisée vers
//!                               Android — rien à embarquer dans l'APK —, c++_shared pour un build natif
//!                               sous Termux, c++ sur Apple/BSD, stdc++ ailleurs)
//!   OELL_ARM_ARCH=<march>       instructions ARM imposées hors -march=native (défaut en croisé vers
//!                               Android arm64 : armv8.2-a+dotprod+fp16 ; chaîne vide = rien imposer)
//!   OELL_CMAKE_ARGS="-DK=V …"   définitions CMake supplémentaires

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    #[cfg(feature = "llama")]
    llama::run();
}

#[cfg(feature = "llama")]
mod llama {
    use std::env;
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::process::Command;

    /// Dans l'ordre d'édition de liens : les dépendants avant leurs dépendances.
    const STATIC_LIBS: [&str; 7] = ["oell_shim", "mtmd", "vendor-hash", "llama", "ggml", "ggml-cpu", "ggml-base"];

    pub fn run() {
        let manifest = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
        for var in [
            "LLAMA_CPP_DIR",
            "OELL_LLAMA_ALLOW_MISMATCH",
            "OELL_GGML_NATIVE",
            "OELL_GGML_OPENMP",
            "OELL_CXX_STDLIB",
            "OELL_ARM_ARCH",
            "OELL_CMAKE_ARGS",
        ] {
            println!("cargo:rerun-if-env-changed={var}");
        }
        println!("cargo:rerun-if-changed=csrc");
        println!("cargo:rerun-if-changed=third_party/LLAMA_CPP_COMMIT");

        let pin = fs::read_to_string(manifest.join("third_party/LLAMA_CPP_COMMIT"))
            .expect("third_party/LLAMA_CPP_COMMIT introuvable")
            .trim()
            .to_owned();
        let dir =
            env::var_os("LLAMA_CPP_DIR").map(PathBuf::from).unwrap_or_else(|| manifest.join("third_party/llama.cpp"));
        check_checkout(&dir, &pin);

        let target = env::var("TARGET").expect("TARGET");
        let host = env::var("HOST").expect("HOST");
        let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
        let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
        let cross = target != host;
        let native = flag("OELL_GGML_NATIVE", !cross);
        let openmp = flag("OELL_GGML_OPENMP", false);
        // Hors -march=native, llama.cpp ne ferait confiance qu'à armv8-a : sans dotprod ni fp16, le
        // décodage serait nettement plus lent sur tout téléphone récent.
        let arm_arch = match env::var("OELL_ARM_ARCH") {
            Ok(v) => v,
            Err(_) if cross && target_os == "android" && target_arch == "aarch64" => {
                "armv8.2-a+dotprod+fp16".to_owned()
            }
            Err(_) => String::new(),
        };

        let mut cfg = cmake::Config::new(manifest.join("csrc"));
        cfg.profile("Release") // toujours optimisé : un llama.cpp en Debug serait inutilisable
            .define("LLAMA_CPP_DIR", &dir)
            .define("OELL_GGML_NATIVE", on_off(native))
            .define("OELL_GGML_OPENMP", on_off(openmp))
            .build_target("oell_shim");
        if !native && !arm_arch.is_empty() {
            cfg.define("GGML_CPU_ARM_ARCH", &arm_arch);
        }
        // Le code Rust s'en sert pour refuser proprement un processeur trop ancien (au lieu d'un SIGILL).
        let built_for = if native { "" } else { arm_arch.as_str() };
        println!("cargo:rustc-env=OELL_ARM_ARCH_BUILD={built_for}");
        if let Ok(extra) = env::var("OELL_CMAKE_ARGS") {
            for tok in extra.split_whitespace() {
                if let Some((k, v)) = tok.strip_prefix("-D").and_then(|kv| kv.split_once('=')) {
                    cfg.define(k, v);
                }
            }
        }
        let dst = cfg.build();

        // Les .a produits par CMake : on les cherche dans l'arbre de build plutôt que de supposer
        // une disposition (lib/, lib64/, ggml/src/…) qui varie selon les versions de llama.cpp.
        let build_dir = dst.join("build");
        let mut search_dirs: Vec<PathBuf> = Vec::new();
        for name in STATIC_LIBS {
            let file = format!("lib{name}.a");
            let Some(path) = find_file(&build_dir, &file) else {
                panic!("\n\n{file} introuvable sous {build_dir:?} : la compilation de llama.cpp a-t-elle réussi ?\n");
            };
            let parent = path.parent().expect("parent").to_path_buf();
            if !search_dirs.contains(&parent) {
                search_dirs.push(parent);
            }
        }
        for d in &search_dirs {
            println!("cargo:rustc-link-search=native={}", d.display());
        }
        for name in STATIC_LIBS {
            println!("cargo:rustc-link-lib=static={name}");
        }

        let stdlib = env::var("OELL_CXX_STDLIB").unwrap_or_else(|_| match target_os.as_str() {
            "android" if cross => "c++_static".to_owned(),
            "android" => "c++_shared".to_owned(),
            "macos" | "ios" | "freebsd" | "openbsd" => "c++".to_owned(),
            _ => "stdc++".to_owned(),
        });
        if stdlib == "c++_static" {
            // libc++_static.a a besoin des symboles de libc++abi.a (exceptions, RTTI).
            // « -bundle » : rustc ne cherche pas ces archives lui-même (sans cela : « could not find native static
            // library `c++_static` ») ; c'est l'éditeur de liens du NDK qui les trouve dans son sysroot.
            println!("cargo:rustc-link-lib=static:-bundle=c++_static");
            println!("cargo:rustc-link-lib=static:-bundle=c++abi");
        } else {
            println!("cargo:rustc-link-lib={stdlib}");
        }
        if openmp {
            println!("cargo:rustc-link-lib={}", if target_os == "android" { "omp" } else { "gomp" });
        }
    }

    fn flag(name: &str, default: bool) -> bool {
        match env::var(name).ok().as_deref() {
            Some("1" | "on" | "ON" | "true") => true,
            Some("0" | "off" | "OFF" | "false") => false,
            _ => default,
        }
    }

    fn on_off(b: bool) -> &'static str {
        if b {
            "ON"
        } else {
            "OFF"
        }
    }

    /// Vérifie que la copie de llama.cpp existe ET qu'elle est au commit épinglé : sans cela, la
    /// coquille serait compilée contre une API que personne n'a vérifiée.
    fn check_checkout(dir: &Path, pin: &str) {
        if !dir.join("include/llama.h").is_file() {
            panic!(
                "\n\nllama.cpp introuvable dans {dir:?}.\n  \
                 → soit : export LLAMA_CPP_DIR=$HOME/llama.cpp   (une copie au commit {pin})\n  \
                 → soit : sh scripts/fetch-llama.sh              (récupère le commit épinglé dans third_party/)\n"
            );
        }
        let git = |args: &[&str]| Command::new("git").arg("-C").arg(dir).args(args).output();
        match git(&["rev-parse", "HEAD"]) {
            Ok(o) if o.status.success() => {
                let head = String::from_utf8_lossy(&o.stdout).trim().to_owned();
                if head != pin {
                    if env::var("OELL_LLAMA_ALLOW_MISMATCH").as_deref() == Ok("1") {
                        println!("cargo:warning=llama.cpp est au commit {head}, pas au commit épinglé {pin}");
                    } else {
                        panic!(
                            "\n\nllama.cpp dans {dir:?} est au commit {head},\n\
                             mais ce projet est épinglé sur {pin}.\n  \
                             → place la copie sur le commit épinglé : git -C {dir:?} checkout {pin}\n  \
                             → ou, en connaissance de cause : OELL_LLAMA_ALLOW_MISMATCH=1\n"
                        );
                    }
                }
                if let Ok(s) = git(&["status", "--porcelain", "--untracked-files=no"]) {
                    if s.status.success() && !s.stdout.is_empty() {
                        println!("cargo:warning=la copie de llama.cpp contient des modifications locales : le commit épinglé ne garantit plus rien");
                    }
                }
            }
            _ => println!(
                "cargo:warning=impossible de vérifier le commit de llama.cpp dans {dir:?} (git absent ou pas un dépôt)"
            ),
        }
    }

    fn find_file(root: &Path, name: &str) -> Option<PathBuf> {
        for entry in fs::read_dir(root).ok()?.flatten() {
            let path = entry.path();
            if path.is_dir() {
                if let Some(found) = find_file(&path, name) {
                    return Some(found);
                }
            } else if path.file_name().is_some_and(|n| n == name) {
                return Some(path);
            }
        }
        None
    }
}
