//! Outils de test partagés (compilés uniquement en `cfg(test)`).

use std::fs::File;
use std::io::Write;
use std::os::fd::OwnedFd;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use crate::device::Device;
use crate::model::Probe;

static N: AtomicU32 = AtomicU32::new(0);

pub(crate) fn temp_fd(content: &[u8]) -> OwnedFd {
    let path =
        std::env::temp_dir().join(format!("oell_test_{}_{}.bin", std::process::id(), N.fetch_add(1, Ordering::SeqCst)));
    File::create(&path).unwrap().write_all(content).unwrap();
    let f = File::open(&path).unwrap();
    std::fs::remove_file(&path).ok(); // le fd reste valide après suppression
    OwnedFd::from(f)
}

/// Fichier factice commençant par le magic GGUF.
pub fn gguf_fd() -> OwnedFd {
    temp_fd(b"GGUF\x03\x00\x00\x00")
}

/// Fichier qui n'est pas un GGUF.
pub fn junk_fd() -> OwnedFd {
    temp_fd(b"ceci n'est pas un modele")
}

/// Appareil confortable : 4 Go de RAM totale, 3 Go disponibles, 8 cœurs dont 4 performants.
pub fn rich_device() -> Device {
    Device { mem_total_mb: 4000, mem_available_mb: 3000, logical_cores: 8, perf_cores: 4, ..Default::default() }
}

/// Sonde modifiable à chaud pour simuler une pression mémoire.
pub fn shared_probe(d: Device) -> (Probe, Arc<Mutex<Device>>) {
    let shared = Arc::new(Mutex::new(d));
    let reader = shared.clone();
    (Box::new(move || reader.lock().unwrap().clone()), shared)
}
