//! Banc comparatif minimal pour le backend `mistralrs`.
//!
//! Usage :
//!   cargo run --release --features mistralrs --example banc_mistralrs -- \
//!     /sdcard/Gguf/Agemma-3-4b-it-Q4_K_M.gguf [prompt] [max_tokens]

use std::fs::File;
use std::io::{self, Write};
use std::os::fd::OwnedFd;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use oell_core::backend::Backend;
use oell_core::inference::{Flow, GenRequest, Sampling};
use oell_core::mistralrs::MistralRsBackend;

fn read_vm_rss_mb() -> Option<f64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let kb: f64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb / 1024.0);
        }
    }
    None
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut pos = Vec::new();
    let mut mmproj: Option<String> = None;
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        if a == "--mmproj" {
            mmproj = it.next();
        } else {
            pos.push(a);
        }
    }
    let path = pos
        .first()
        .map(String::as_str)
        .unwrap_or("/sdcard/Gguf/Agemma-3-4b-it-Q4_K_M.gguf");
    let prompt = pos
        .get(1)
        .map(String::as_str)
        .unwrap_or("Explique en 3 phrases concises comment fonctionne le cache KV dans un LLM.");
    let max_new_tokens: u32 = pos.get(2).and_then(|s| s.parse().ok()).unwrap_or(128);

    eprintln!("[banc] modèle : {path}");
    if let Some(m) = mmproj.as_deref() {
        eprintln!("[banc] mmproj : {m}");
    }
    eprintln!("[banc] max_new_tokens : {max_new_tokens}");
    if let Some(rss) = read_vm_rss_mb() {
        eprintln!("[banc] RSS initial : {rss:.1} Mo");
    }

    let file = File::open(path)?;
    let fd: OwnedFd = file.into();

    let mut backend = MistralRsBackend::new();
    let t_load = Instant::now();
    backend.load_model(fd)?;
    if let Some(m) = mmproj.as_deref() {
        let mm_file = File::open(m)?;
        backend.load_projector(mm_file.into())?;
    }
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let req = GenRequest {
        prompt: prompt.to_string(),
        images: Vec::new(),
        max_new_tokens,
        sampling: Sampling {
            temperature: 0.2,
            top_p: 0.9,
            top_k: 40,
            repeat_penalty: 1.0,
        },
    };
    let cancel = AtomicBool::new(false);

    let t_gen = Instant::now();
    let mut ttft_ms: Option<f64> = None;
    let mut out = io::stdout();

    let stats = backend.generate(&req, &cancel, &mut |piece| {
        if ttft_ms.is_none() {
            ttft_ms = Some(t_gen.elapsed().as_secs_f64() * 1000.0);
        }
        let _ = write!(out, "{piece}");
        let _ = out.flush();
        Flow::Continue
    })?;
    writeln!(out)?;

    let total_s = t_gen.elapsed().as_secs_f64();
    let tok_s = if total_s > 0.0 {
        stats.generated_tokens as f64 / total_s
    } else {
        0.0
    };

    eprintln!("\n[banc] chargement (fd) : {load_ms:.1} ms");
    if let Some(t) = ttft_ms {
        eprintln!("[banc] TTFT (inclut chargement effectif) : {t:.1} ms");
    }
    eprintln!(
        "[banc] prompt_tokens={} generated_tokens={} stop={:?}",
        stats.prompt_tokens, stats.generated_tokens, stats.stop
    );
    eprintln!("[banc] durée={total_s:.2} s  débit={tok_s:.2} tok/s");
    if let Some(rss) = read_vm_rss_mb() {
        eprintln!("[banc] RSS final : {rss:.1} Mo");
    }

    Ok(())
}
