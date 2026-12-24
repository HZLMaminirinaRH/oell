//! Banc de mesure sur l'appareil. Sous Termux :
//!
//!   LLAMA_CPP_DIR=$HOME/llama.cpp cargo run -j4 --release --features llama --example banc -- MODELE.gguf MODE
//!
//! MODE `chaleur` : débit et température pour 4, 3 et 2 threads, attente active 50 puis 0.
//!   Options : --secondes N (durée par réglage, défaut 120)
//!   · --repos N (attente maximale de refroidissement, défaut 240).
//! MODE `long` : longue conversation par le moteur complet ; à chaque tour débit et taille du prompt,
//!   tous les 3 tours un rappel d'une information donnée au début (hors historique).
//!   Options : --tours N (défaut 12) · --threads N (0 = automatique).

use std::fs::{self, File};
use std::os::fd::OwnedFd;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::{Duration, Instant};

use oell_core::inference::{Flow, Sampling};
use oell_core::llama::{Context, GenParams, LlamaBackend, LlamaOptions, Model};
use oell_core::model::ModelContext;
use oell_core::policy::Policy;
use oell_core::template::{ChatFormat, Message, Role};

type Res<T> = Result<T, Box<dyn std::error::Error>>;

/// Affiche les lignes de mesure du moteur (jetons réutilisés, durées).
struct Logger;
impl log::Log for Logger {
    fn enabled(&self, m: &log::Metadata) -> bool {
        m.level() <= log::Level::Info && m.target() != "llama"
    }
    fn log(&self, r: &log::Record) {
        if self.enabled(r.metadata()) {
            println!("    {}", r.args());
        }
    }
    fn flush(&self) {}
}

/// Zone thermique la plus chaude, en °C (zones « cpu » si elles sont nommées, sinon toutes).
fn temperature() -> Option<f32> {
    let (mut cpu, mut any) = (None::<f32>, None::<f32>);
    for dir in fs::read_dir("/sys/class/thermal").ok()?.flatten() {
        let path = dir.path();
        let Ok(raw) = fs::read_to_string(path.join("temp")) else { continue };
        let Ok(milli) = raw.trim().parse::<f32>() else { continue };
        if !(1_000.0..150_000.0).contains(&milli) {
            continue;
        }
        let t = milli / 1000.0;
        any = Some(any.map_or(t, |a| a.max(t)));
        if fs::read_to_string(path.join("type")).is_ok_and(|k| k.to_lowercase().contains("cpu")) {
            cpu = Some(cpu.map_or(t, |a| a.max(t)));
        }
    }
    cpu.or(any)
}

fn degrees(t: Option<f32>) -> String {
    t.map_or_else(|| "?".into(), |t| format!("{t:.0}"))
}

/// Attend le retour près de la température de départ (`rest` secondes au plus).
fn cool_down(base: Option<f32>, rest: u64) {
    let Some(base) = base else {
        std::thread::sleep(Duration::from_secs(rest.min(90)));
        return;
    };
    let start = Instant::now();
    while start.elapsed() < Duration::from_secs(rest) && temperature().is_some_and(|t| t > base + 4.0) {
        std::thread::sleep(Duration::from_secs(5));
    }
}

fn open(path: &str) -> Res<OwnedFd> {
    Ok(OwnedFd::from(File::open(path)?))
}

fn heat(path: &str, seconds: u64, rest: u64) -> Res<()> {
    let model = Arc::new(Model::load(open(path)?)?);
    let is_control = |marker: &str| {
        let ids = model.tokenize(marker, false, true).unwrap_or_default();
        ids.len() == 1 && model.piece_lossy(ids[0], true).is_some_and(|(s, _)| s == marker)
    };
    let format = ChatFormat::detect(is_control).ok_or("famille de gabarit inconnue")?;
    let question = "Explique en détail, avec des exemples, la séparation des pouvoirs. ".repeat(12);
    let prompt = format.render(&[Message { role: Role::User, content: question }], false);
    let sampling = Sampling::from(&Policy::default());
    let base = temperature();
    println!("Température de départ : {} °C ; {seconds} s par réglage", degrees(base));
    println!("threads attente | génération j/s (début → fin, moyenne) | prompt j/s | °C (début, max)");
    for poll in [50, 0] {
        for threads in [4, 3, 2] {
            cool_down(base, rest);
            let mut ctx = Context::new(&model, 2048, threads)?;
            ctx.warmup()?;
            // Comme dans l'application à chaud : pool de 4, moins de threads actifs, sans recréer le contexte.
            ctx.set_poll(poll, 4)?;
            ctx.set_threads(threads)?;
            let cancel = AtomicBool::new(false);
            let (start, t0) = (Instant::now(), temperature());
            let mut max = t0;
            let (mut tokens, mut decode_ms, mut read, mut prefill_ms) = (0u32, 0.0f64, 0u32, 0.0f64);
            let (mut first, mut last) = (None, 0.0);
            while start.elapsed() < Duration::from_secs(seconds) {
                ctx.reset();
                let params = GenParams {
                    prompt: &prompt,
                    max_new: 128,
                    sampling: &sampling,
                    suppress_thinking: true,
                    render_special: false,
                };
                let mut n = 0u32;
                let out = ctx.generate(&params, &cancel, &mut |_| {
                    n += 1;
                    if n % 16 == 0 {
                        if let Some(t) = temperature() {
                            max = Some(max.map_or(t, |m| m.max(t)));
                        }
                    }
                    Flow::Continue
                })?;
                tokens += out.generated_tokens;
                decode_ms += out.decode_ms;
                read += out.prompt_tokens - out.reused_tokens;
                prefill_ms += out.prefill_ms;
                if out.decode_ms > 0.0 {
                    last = f64::from(out.generated_tokens) * 1000.0 / out.decode_ms;
                    first.get_or_insert(last);
                }
            }
            println!(
                "{threads:>7} {poll:>7} | {:.2} → {last:.2}, {:.2} | {:.1} | {}, {}",
                first.unwrap_or(0.0),
                f64::from(tokens) * 1000.0 / decode_ms.max(1.0),
                f64::from(read) * 1000.0 / prefill_ms.max(1.0),
                degrees(t0),
                degrees(max)
            );
        }
    }
    Ok(())
}

const QUESTIONS: [&str; 6] = [
    "Présente les principales institutions prévues par la Constitution malgache.",
    "Développe le rôle du président de la République.",
    "Et le Parlement ? Explique ses deux chambres.",
    "Quel est le rôle de la Haute Cour constitutionnelle ?",
    "Compare cela avec le rôle du gouvernement.",
    "Donne une méthode pour réviser ce cours.",
];

fn long(path: &str, turns: usize, threads: u32) -> Res<()> {
    let backend = Box::new(LlamaBackend::new(LlamaOptions::default()));
    let engine = ModelContext::load(backend, open(path)?, 4096, threads)?;
    let system = "Réponds en français, 250 mots au plus. « Malgache » désigne Madagascar. N'invente ni loi ni date.";
    let mut history = vec![Message { role: Role::System, content: system.into() }];
    let ask = |history: &[Message], question: String, max: u32| {
        let mut msgs = history.to_vec();
        msgs.push(Message { role: Role::User, content: question });
        engine.chat_stream(msgs, Vec::new(), max, &mut |_| true)
    };
    println!("Politique : {:?}", engine.policy());
    for turn in 1..=turns {
        let mut question = QUESTIONS[(turn - 1) % QUESTIONS.len()].to_string();
        if turn == 1 {
            question = format!("Retiens ceci : le numéro de mon dossier est 7429. {question}");
        }
        let out = ask(&history, question.clone(), 384)?;
        println!(
            "TOUR {turn} | prompt {} jetons | {:.2} j/s | {:.0} s | {:?} | {} °C",
            out.prompt_tokens,
            out.tok_per_s,
            out.seconds,
            out.stop,
            degrees(temperature())
        );
        println!("Q : {question}\nR : {}\n", out.text.trim());
        history.push(Message { role: Role::User, content: question });
        history.push(Message { role: Role::Assistant, content: out.text });
        if turn % 3 == 0 {
            let probe = ask(&history, "Quel est le numéro de mon dossier ? Réponds par le numéro.".into(), 32)?;
            let found = if probe.text.contains("7429") { "OUI" } else { "NON" };
            println!("RAPPEL après le tour {turn} : {found} ({})\n", probe.text.trim());
        }
    }
    Ok(())
}

fn main() -> Res<()> {
    log::set_logger(&Logger).map_err(|e| e.to_string())?;
    log::set_max_level(log::LevelFilter::Info);
    let args: Vec<String> = std::env::args().skip(1).collect();
    let value = |name: &str, default: u64| {
        args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)?.parse().ok()).unwrap_or(default)
    };
    let (Some(path), Some(mode)) = (args.first(), args.get(1)) else {
        return Err("usage : banc MODELE.gguf chaleur|long [--secondes N] [--tours N] [--threads N]".into());
    };
    println!("== {mode} : {path}");
    match mode.as_str() {
        "chaleur" => heat(path, value("--secondes", 120), value("--repos", 240)),
        "long" => long(path, value("--tours", 12) as usize, value("--threads", 0) as u32),
        other => Err(format!("mode inconnu : {other}").into()),
    }
}
