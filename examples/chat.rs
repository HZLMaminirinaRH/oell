//! Conversation de test du backend llama.cpp (étape 2b), avec mesures. Sous Termux :
//!
//!   export LLAMA_CPP_DIR=$HOME/llama.cpp
//!   cargo run -j4 --release --features llama --example chat -- ~/models/gemma-4-E4B-it-Q3_K_M.gguf
//!
//! Sans `--prompt`, c'est un REPL (`/quit`, `/reset`, `/mem`). Avec un ou plusieurs `--prompt`, les
//! tours s'enchaînent dans la même conversation puis le programme s'arrête.
//!
//! Options : --ctx N · --threads N · --max-new N · --lazy on|auto|off (défaut on) · --repack on|off (défaut off)
//!           --system TEXTE · --prompt TEXTE (répétable) · --raw (montre les jetons de contrôle) · -v
//! Vision  : --mmproj FICHIER (projecteur multimodal) · --image FICHIER (JPEG ou PNG, joint au --prompt
//!           suivant ; dans le REPL : /image FICHIER) · --image-tokens N (plafond par image, défaut 280)
//!           --vision demand|resident (le projecteur est chargé à chaque image puis libéré, ou gardé ; défaut demand)
//!
//! Il passe par `ModelContext`, donc toute la chaîne est exercée : gabarit, neutralisation,
//! ajustement du contexte, politique adaptative, contrôleur, retour arrière.

use std::fs::File;
use std::io::{BufRead, Write};
use std::os::fd::OwnedFd;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use oell_core::device::Device;
use oell_core::llama::{Lazy, LlamaBackend, LlamaOptions, LoadOptions, VisionResidency};
use oell_core::model::ModelContext;
use oell_core::template::{Message, Role};

struct Logger {
    verbose: bool,
}

impl log::Log for Logger {
    fn enabled(&self, m: &log::Metadata) -> bool {
        if m.target() == "llama" {
            self.verbose || m.level() <= log::Level::Warn
        } else {
            m.level() <= log::Level::Info || self.verbose
        }
    }
    fn log(&self, r: &log::Record) {
        if !self.enabled(r.metadata()) {
            return;
        }
        if r.target() == "llama" {
            eprintln!("[llama] {}", r.args());
        } else {
            eprintln!("{}", r.args());
        }
    }
    fn flush(&self) {}
}

struct Prompt {
    text: String,
    image: Option<PathBuf>,
}

struct Args {
    model: PathBuf,
    mmproj: Option<PathBuf>,
    image_tokens: u32,
    vision: VisionResidency,
    ctx: u32,
    threads: u32,
    max_new: u32,
    lazy: Lazy,
    repack: bool,
    raw: bool,
    verbose: bool,
    system: Option<String>,
    prompts: Vec<Prompt>,
}

fn parse_args() -> Result<Args, String> {
    let mut a = Args {
        model: PathBuf::new(),
        mmproj: None,
        image_tokens: 280,
        vision: VisionResidency::OnDemand,
        ctx: 0,
        threads: 0,
        max_new: 256,
        lazy: Lazy::On,
        repack: false,
        raw: false,
        verbose: false,
        system: None,
        prompts: Vec::new(),
    };
    let mut have_model = false;
    let mut pending_image: Option<PathBuf> = None;
    let mut it = std::env::args().skip(1);
    let num = |v: Option<String>, flag: &str| -> Result<u32, String> {
        v.ok_or(format!("{flag} attend une valeur"))?.parse().map_err(|_| format!("{flag} : nombre invalide"))
    };
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--ctx" => a.ctx = num(it.next(), "--ctx")?,
            "--threads" => a.threads = num(it.next(), "--threads")?,
            "--max-new" => a.max_new = num(it.next(), "--max-new")?,
            "--lazy" => {
                a.lazy = match it.next().as_deref() {
                    Some("on") => Lazy::On,
                    Some("auto") => Lazy::Auto,
                    Some("off") => Lazy::Off,
                    _ => return Err("--lazy attend on, auto ou off".into()),
                }
            }
            "--repack" => {
                a.repack = match it.next().as_deref() {
                    Some("on") => true,
                    Some("off") => false,
                    _ => return Err("--repack attend on ou off".into()),
                }
            }
            "--system" => a.system = Some(it.next().ok_or("--system attend un texte")?),
            "--prompt" => {
                let text = it.next().ok_or("--prompt attend un texte")?;
                a.prompts.push(Prompt { text, image: pending_image.take() });
            }
            "--mmproj" => a.mmproj = Some(PathBuf::from(it.next().ok_or("--mmproj attend un fichier")?)),
            "--image" => pending_image = Some(PathBuf::from(it.next().ok_or("--image attend un fichier")?)),
            "--image-tokens" => a.image_tokens = num(it.next(), "--image-tokens")?,
            "--vision" => {
                a.vision = match it.next().as_deref() {
                    Some("demand") => VisionResidency::OnDemand,
                    Some("resident") => VisionResidency::Resident,
                    _ => return Err("--vision attend demand ou resident".into()),
                }
            }
            "--raw" => a.raw = true,
            "-v" => a.verbose = true,
            other if other.starts_with('-') => return Err(format!("option inconnue : {other}")),
            other => {
                a.model = PathBuf::from(other);
                have_model = true;
            }
        }
    }
    if !have_model {
        return Err("usage : chat <modele.gguf> [--mmproj F] [--image F] [--image-tokens N] [--vision demand|resident] [--ctx N] [--threads N] [--max-new N] [--lazy on|auto|off] [--repack on|off] [--system T] [--prompt T]... [--raw] [-v]".into());
    }
    Ok(a)
}

fn mem_line(label: &str, d: &Device, faults_base: u64) -> String {
    format!(
        "[mesure] {label} : RssAnon {} Mo | RssFile {} Mo | MemAvailable {} Mo | défauts de page majeurs +{}",
        d.proc_anon_mb,
        d.proc_file_mb,
        d.mem_available_mb,
        d.major_faults.saturating_sub(faults_base)
    )
}

fn turn(engine: &ModelContext, history: &mut Vec<Message>, text: &str, image: Option<&PathBuf>, max_new: u32) {
    let images = match image {
        Some(path) => match std::fs::read(path) {
            Ok(bytes) => {
                println!("(image jointe : {} — {} Ko)", path.display(), bytes.len() / 1024);
                vec![bytes]
            }
            Err(e) => {
                println!("\n[erreur] image illisible ({}) : {e}\n", path.display());
                return;
            }
        },
        None => Vec::new(),
    };
    history.push(Message { role: Role::User, content: text.to_owned() });
    let before = Device::probe();
    let t0 = Instant::now();
    match engine.chat(history.clone(), images, max_new) {
        Ok(answer) => {
            println!("\n{answer}\n");
            let p = engine.policy();
            println!(
                "[mesure] tour : {:.1} s | contexte {} | threads {}",
                t0.elapsed().as_secs_f64(),
                p.n_ctx,
                p.n_threads
            );
            println!("{}", mem_line("après le tour", &Device::probe(), before.major_faults));
            history.push(Message { role: Role::Assistant, content: answer });
        }
        Err(e) => {
            println!("\n[erreur] {e}\n");
            history.pop();
        }
    }
}

fn main() -> ExitCode {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    log::set_logger(Box::leak(Box::new(Logger { verbose: args.verbose }))).ok();
    log::set_max_level(log::LevelFilter::Trace);

    println!("== oell chat : étape 2b ==");
    println!("llama.cpp : {}", oell_core::llama::system_info().trim());
    println!(
        "réglages  : lazy {:?} | repack {} | ctx demandé {} | threads demandés {} | max-new {}{}",
        args.lazy,
        if args.repack { "on" } else { "off" },
        args.ctx,
        args.threads,
        args.max_new,
        if args.raw { " | RAW" } else { "" }
    );

    let file = match File::open(&args.model) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("impossible d'ouvrir {} : {e}", args.model.display());
            return ExitCode::from(2);
        }
    };
    let opts = LlamaOptions {
        load: LoadOptions { lazy: args.lazy, repack: args.repack },
        suppress_thinking: !args.raw,
        render_special: args.raw,
        image_max_tokens: args.image_tokens,
        vision: args.vision,
    };

    let d0 = Device::probe();
    let t0 = Instant::now();
    let engine =
        match ModelContext::load(Box::new(LlamaBackend::new(opts)), OwnedFd::from(file), args.ctx, args.threads) {
            Ok(e) => e,
            Err(e) => {
                println!("[erreur] chargement impossible : {e}");
                return ExitCode::FAILURE;
            }
        };
    let p = engine.policy();
    println!(
        "[mesure] chargement complet : {:.1} s | politique : contexte {} · threads {}",
        t0.elapsed().as_secs_f64(),
        p.n_ctx,
        p.n_threads
    );
    println!("{}", mem_line("après le chargement", &Device::probe(), d0.major_faults));

    if let Some(mmproj) = &args.mmproj {
        let file = match File::open(mmproj) {
            Ok(f) => f,
            Err(e) => {
                println!("[erreur] impossible d'ouvrir {} : {e}", mmproj.display());
                return ExitCode::FAILURE;
            }
        };
        let t1 = Instant::now();
        if let Err(e) = engine.attach_vision(OwnedFd::from(file)) {
            println!("[erreur] projecteur : {e}");
            return ExitCode::FAILURE;
        }
        let p = engine.policy();
        println!(
            "[mesure] projecteur prêt : {:.1} s | {} | plafond {} jetons par image | contexte {} · threads {}",
            t1.elapsed().as_secs_f64(),
            match args.vision {
                VisionResidency::Resident => "gardé en mémoire",
                VisionResidency::OnDemand => "libéré après chaque image",
            },
            args.image_tokens,
            p.n_ctx,
            p.n_threads
        );
        println!("{}", mem_line("après le projecteur", &Device::probe(), d0.major_faults));
    }

    let mut history: Vec<Message> = Vec::new();
    if let Some(s) = &args.system {
        history.push(Message { role: Role::System, content: s.clone() });
    }

    if !args.prompts.is_empty() {
        for pr in &args.prompts {
            println!("\n> {}", pr.text);
            turn(&engine, &mut history, &pr.text, pr.image.as_ref(), args.max_new);
        }
        return ExitCode::SUCCESS;
    }

    println!("\nREPL : /quit pour sortir, /reset pour oublier la conversation, /mem pour la mémoire, /image FICHIER pour joindre une image au message suivant.");
    let mut next_image: Option<PathBuf> = None;
    let stdin = std::io::stdin();
    loop {
        print!("> ");
        std::io::stdout().flush().ok();
        let Some(Ok(line)) = stdin.lock().lines().next() else { break };
        let line = line.trim();
        match line {
            "" => continue,
            "/quit" | "/exit" => break,
            "/reset" => {
                history.retain(|m| m.role == Role::System);
                println!("(conversation oubliée)");
            }
            "/mem" => println!("{}", mem_line("maintenant", &Device::probe(), d0.major_faults)),
            cmd if cmd.starts_with("/image ") => {
                next_image = Some(PathBuf::from(cmd.trim_start_matches("/image ").trim()));
                println!("(l'image sera jointe au prochain message)");
            }
            text => turn(&engine, &mut history, text, next_image.take().as_ref(), args.max_new),
        }
    }
    ExitCode::SUCCESS
}
