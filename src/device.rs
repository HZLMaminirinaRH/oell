//! Mesure des ressources de l'appareil **à l'exécution** (Linux / Android).
//!
//! Les parseurs sont des fonctions pures (testées sur des extraits réels de /proc) ;
//! seules `Device::probe` et les `read_*` touchent au système de fichiers.
//! Tout est « au mieux » : une source illisible donne `None`, jamais une panique.

pub const MB: u64 = 1024 * 1024;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Device {
    pub mem_total_mb: u64,
    /// `MemAvailable` : mémoire récupérable sans swap (cache de pages inclus, en partie).
    pub mem_available_mb: u64,
    /// Mémoire anonyme du processus — `RssAnon` : KV cache et buffers de calcul, mais aussi le projecteur
    /// mmproj chargé et d'éventuelles copies de poids (repack), qu'une reconstruction du contexte ne libère pas.
    pub proc_anon_mb: u64,
    /// Pages de fichier mappées du processus (poids mmap) — `RssFile`. Réclamables par le noyau, et donc
    /// comptées dans `MemAvailable` : voir `available_floor_mb`.
    pub proc_file_mb: u64,
    /// Défauts de page majeurs cumulés du processus : signal de « thrash » quand les poids mmap
    /// ne tiennent plus en RAM.
    pub major_faults: u64,
    /// Marge restante sous le plafond cgroup, si un plafond fini existe et est lisible.
    pub cgroup_headroom_mb: Option<u64>,
    /// Marge restante sous `RLIMIT_AS`, si fini.
    pub rlimit_headroom_mb: Option<u64>,
    pub logical_cores: u32,
    /// Cœurs « performants » (heuristique : ≥ 80 % de la fréquence max).
    pub perf_cores: u32,
}

impl Device {
    pub fn probe() -> Self {
        let (mem_total_mb, mem_available_mb) = read("/proc/meminfo").and_then(|s| parse_meminfo(&s)).unwrap_or((0, 0));
        let pm = read("/proc/self/status").map(|s| parse_proc_status(&s)).unwrap_or_default();
        let major_faults = read("/proc/self/stat").and_then(|s| parse_majflt(&s)).unwrap_or(0);
        let (logical_cores, perf_cores) = probe_cores();
        Self {
            mem_total_mb,
            mem_available_mb,
            proc_anon_mb: pm.anon_mb,
            proc_file_mb: pm.file_mb,
            major_faults,
            cgroup_headroom_mb: cgroup_headroom_mb(),
            rlimit_headroom_mb: rlimit_headroom_mb(pm.vm_size_mb),
            logical_cores,
            perf_cores,
        }
    }

    /// Marge de sécurité laissée au système : max(512 Mo, 1/8 de la RAM totale).
    pub fn safety_margin_mb(&self) -> u64 {
        (self.mem_total_mb / 8).max(512)
    }

    /// Plancher de mémoire « disponible » à conserver **après** nos allocations : le plus grand de la marge
    /// de sécurité et de nos propres pages de poids résidentes (`RssFile`). `MemAvailable` compte ces pages
    /// comme récupérables ; si nos allocations les chassent, les poids sont relus depuis le stockage à chaque
    /// jeton (thrash du mmap).
    pub fn available_floor_mb(&self) -> u64 {
        self.safety_margin_mb().max(self.proc_file_mb)
    }

    /// Mémoire qu'on peut allouer **en plus** de ce que le processus occupe déjà (rien n'est libéré).
    pub fn spendable_mb(&self) -> u64 {
        self.spendable_after_release_mb(0)
    }

    /// Mémoire que le moteur peut dépenser en allocations anonymes une fois libérés `release_mb` Mo
    /// (typiquement l'ancien contexte, que la reconstruction libère avant d'allouer le nouveau).
    ///
    /// - physique : `MemAvailable + release − max(marge, RssFile)` ;
    /// - cgroup et `RLIMIT_AS` : marge restante + `release`, moins la marge de sécurité.
    ///
    /// N'ajouter que ce qui revient réellement : les poids (mmap, copies de repack) restent en place, donc
    /// compter toute la mémoire anonyme promettrait une mémoire qui ne reviendra pas.
    pub fn spendable_after_release_mb(&self, release_mb: u64) -> u64 {
        let margin = self.safety_margin_mb();
        let mut budget = self.mem_available_mb.saturating_add(release_mb).saturating_sub(self.available_floor_mb());
        if let Some(c) = self.cgroup_headroom_mb {
            budget = budget.min(c.saturating_add(release_mb).saturating_sub(margin));
        }
        if let Some(r) = self.rlimit_headroom_mb {
            budget = budget.min(r.saturating_add(release_mb).saturating_sub(margin));
        }
        budget
    }
}

// ───────────────────────────── parseurs purs ─────────────────────────────

fn field_kb(text: &str, key: &str) -> Option<u64> {
    text.lines().find_map(|l| {
        let rest = l.strip_prefix(key)?.strip_prefix(':')?;
        rest.split_whitespace().next()?.parse().ok()
    })
}

/// `/proc/meminfo` → (MemTotal, MemAvailable) en Mo.
pub fn parse_meminfo(s: &str) -> Option<(u64, u64)> {
    Some((field_kb(s, "MemTotal")? / 1024, field_kb(s, "MemAvailable")? / 1024))
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ProcMem {
    pub anon_mb: u64,
    pub file_mb: u64,
    pub vm_size_mb: u64,
}

/// `/proc/self/status` → RssAnon / RssFile / VmSize en Mo (0 si absent).
pub fn parse_proc_status(s: &str) -> ProcMem {
    let get = |k: &str| field_kb(s, k).unwrap_or(0) / 1024;
    ProcMem { anon_mb: get("RssAnon"), file_mb: get("RssFile"), vm_size_mb: get("VmSize") }
}

/// `/proc/self/stat` → champ 12 (`majflt`). Le nom de commande (champ 2) peut contenir espaces
/// et parenthèses : on coupe donc après la **dernière** `)`.
pub fn parse_majflt(stat: &str) -> Option<u64> {
    let rest = stat.rsplit_once(')')?.1;
    rest.split_whitespace().nth(9)?.parse().ok()
}

/// Valeur de plafond cgroup : "max" ou valeur « illimitée » du cgroup v1 → `None`.
pub fn parse_cgroup_value(s: &str) -> Option<u64> {
    let t = s.trim();
    if t == "max" {
        return None;
    }
    let v: u64 = t.parse().ok()?;
    (v < (1u64 << 60)).then_some(v)
}

pub fn headroom_mb(limit: &str, usage: &str) -> Option<u64> {
    let limit = parse_cgroup_value(limit)?;
    let usage: u64 = usage.trim().parse().ok()?;
    Some(limit.saturating_sub(usage) / MB)
}

/// Nombre de cœurs dont la fréquence max atteint 80 % de la plus haute (heuristique big.LITTLE).
pub fn count_perf_cores(max_freqs_khz: &[u64]) -> u32 {
    let Some(&max) = max_freqs_khz.iter().max() else { return 0 };
    max_freqs_khz.iter().filter(|&&f| f * 10 >= max * 8).count() as u32
}

// ───────────────────────────── accès système ─────────────────────────────

fn read(path: &str) -> Option<String> {
    std::fs::read_to_string(path).ok()
}

fn cgroup_headroom_mb() -> Option<u64> {
    // cgroup v2 : chemin du processus lu dans /proc/self/cgroup ("0::/chemin")
    let rel = read("/proc/self/cgroup")
        .and_then(|s| s.lines().find_map(|l| l.strip_prefix("0::").map(|p| p.trim().to_string())))
        .unwrap_or_default();
    let base = format!("/sys/fs/cgroup{rel}");
    let limit = read(&format!("{base}/memory.max")).or_else(|| read("/sys/fs/cgroup/memory/memory.limit_in_bytes"))?;
    let usage =
        read(&format!("{base}/memory.current")).or_else(|| read("/sys/fs/cgroup/memory/memory.usage_in_bytes"))?;
    headroom_mb(&limit, &usage)
}

fn rlimit_headroom_mb(vm_size_mb: u64) -> Option<u64> {
    let mut r = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
    // SAFETY: `r` est une structure rlimit valide, écrite par getrlimit.
    let rc = unsafe { libc::getrlimit(libc::RLIMIT_AS, &mut r) };
    if rc != 0 || r.rlim_cur == libc::RLIM_INFINITY {
        return None;
    }
    // `rlim_t` vaut u32 sur Android 32 bits : le cast est nécessaire pour rester portable.
    #[allow(clippy::unnecessary_cast)]
    let limit_mb = r.rlim_cur as u64 / MB;
    Some(limit_mb.saturating_sub(vm_size_mb))
}

fn probe_cores() -> (u32, u32) {
    let logical = std::thread::available_parallelism().map(|n| n.get() as u32).unwrap_or(1);
    let freqs: Vec<u64> = (0..logical)
        .filter_map(|i| {
            read(&format!("/sys/devices/system/cpu/cpu{i}/cpufreq/cpuinfo_max_freq"))?.trim().parse::<u64>().ok()
        })
        .collect();
    let perf = if freqs.is_empty() { logical.min(4) } else { count_perf_cores(&freqs) };
    (logical, perf.clamp(1, logical))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn meminfo() {
        let s = "MemTotal:        3869420 kB\nMemFree:          120000 kB\nMemAvailable:    1871836 kB\n";
        assert_eq!(parse_meminfo(s), Some((3778, 1827)));
        assert_eq!(parse_meminfo("MemTotal: 10 kB\n"), None);
    }

    #[test]
    fn proc_status() {
        let s =
            "Name:\toell\nVmSize:\t 9000000 kB\nVmRSS:\t 3000000 kB\nRssAnon:\t  800000 kB\nRssFile:\t 2200000 kB\n";
        let p = parse_proc_status(s);
        assert_eq!((p.anon_mb, p.file_mb, p.vm_size_mb), (781, 2148, 8789));
        assert_eq!(parse_proc_status(""), ProcMem::default());
    }

    #[test]
    fn majflt_handles_tricky_comm() {
        let s = "4242 (com.oell (app) x) S 1 2 3 4 5 6 700 8 9345 10 11";
        assert_eq!(parse_majflt(s), Some(9345));
        assert_eq!(parse_majflt("pas de parenthèse"), None);
    }

    #[test]
    fn cgroup_values() {
        assert_eq!(parse_cgroup_value("max\n"), None);
        assert_eq!(parse_cgroup_value("9223372036854771712"), None);
        assert_eq!(headroom_mb("3221225472", "1073741824"), Some(2048));
        assert_eq!(headroom_mb("max", "1"), None);
        assert_eq!(headroom_mb("100", "200"), Some(0));
    }

    #[test]
    fn perf_cores_heuristic() {
        assert_eq!(count_perf_cores(&[3000, 2500, 2500, 2500, 1800, 1800, 1800, 1800]), 4);
        assert_eq!(count_perf_cores(&[]), 0);
    }

    #[test]
    fn spendable_respects_caps_and_margin() {
        let d = Device { mem_total_mb: 4000, mem_available_mb: 2000, proc_anon_mb: 300, ..Default::default() };
        assert_eq!(d.safety_margin_mb(), 512);
        // rien n'est libéré : seul le disponible compte, la mémoire anonyme du processus n'est pas rajoutée
        assert_eq!(d.spendable_mb(), 2000 - 512);
        // 300 Mo libérés (ancien contexte) : ils s'ajoutent au disponible
        assert_eq!(d.spendable_after_release_mb(300), 2000 + 300 - 512);
        let capped = Device { cgroup_headroom_mb: Some(1000), ..d.clone() };
        assert_eq!(capped.spendable_after_release_mb(300), 1000 + 300 - 512);
        let limited = Device { rlimit_headroom_mb: Some(900), ..d.clone() };
        assert_eq!(limited.spendable_after_release_mb(300), 900 + 300 - 512);
        let big = Device { mem_total_mb: 16000, mem_available_mb: 4000, ..Default::default() };
        assert_eq!(big.safety_margin_mb(), 2000);
    }

    #[test]
    fn own_weight_pages_are_not_spendable() {
        // ≈ 7,5 Go de RAM, poids mappés : 2324 Mo résidents, que le noyau compte comme « disponibles »
        let d = phone(4316, 2324);
        assert_eq!(d.safety_margin_mb(), 937);
        assert_eq!(d.available_floor_mb(), 2324);
        assert_eq!(d.spendable_mb(), 4316 - 2324);
        // peu de pages de poids résidentes : la marge de sécurité reprend la main
        let few = Device { proc_file_mb: 100, ..d.clone() };
        assert_eq!(few.available_floor_mb(), 937);
        assert_eq!(few.spendable_mb(), 4316 - 937);
        // les poids ne tiennent pas à côté du reste : rien à dépenser, sans dépassement arithmétique
        let tight = Device { mem_available_mb: 1827, ..d };
        assert_eq!(tight.spendable_mb(), 0);
    }

    /// Téléphone d'≈ 7,5 Go de RAM (marge de sécurité : 937 Mo).
    fn phone(avail: u64, file: u64) -> Device {
        Device { mem_total_mb: 7500, mem_available_mb: avail, proc_file_mb: file, ..Default::default() }
    }

    #[test]
    fn budget_grows_with_available_memory_and_shrinks_with_resident_weights() {
        // L'ancien budget (MemAvailable + RssAnon − marge) décroissait quand la mémoire disponible augmentait.
        for file in [0, 600, 2324, 3762] {
            for release in [0, 280, 1000] {
                let mut previous = 0;
                for avail in (0..=8000).step_by(250) {
                    let now = phone(avail, file).spendable_after_release_mb(release);
                    assert!(now >= previous, "avail={avail} file={file} release={release}");
                    previous = now;
                }
            }
        }
        for avail in [1000, 4000] {
            let mut previous = u64::MAX;
            for file in (0..=4000).step_by(250) {
                let now = phone(avail, file).spendable_mb();
                assert!(now <= previous, "avail={avail} file={file}");
                previous = now;
            }
        }
    }

    #[test]
    fn probe_never_panics() {
        let d = Device::probe();
        assert!(d.logical_cores >= 1 && d.perf_cores >= 1);
    }
}
