//! Schéma électrique à partir d'une liste de composants à deux bornes, une ligne par composant :
//! `nom type nœud+ nœud- valeur` (nœud `0` = masse ; pour une diode, le premier nœud est l'anode).
//! Le placement suit les montages en échelle (antenne, adaptation, redressement, filtre, charge) : un nœud par
//! colonne sur le rail du haut, la masse en bas. Les contrôles et les calculs sont faits ici, pas par le modèle.

use std::collections::{HashMap, HashSet};
use std::f64::consts::PI;
use std::fmt::Write;

use serde_json::json;

use crate::error::OellError;

const MAX_PARTS: usize = 40;
const SLOT: f32 = 80.0;
const GAP: f32 = 120.0;
const HEIGHT: f32 = 160.0;
const LEVEL: f32 = 70.0;
const GROUND: &str = "0";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Antenna,
    Resistor,
    Capacitor,
    Inductor,
    Diode,
    Source,
}

#[derive(Debug)]
pub struct Part {
    pub name: String,
    pub kind: Kind,
    pub a: String,
    pub b: String,
    pub value: String,
}

fn kind_of(word: &str) -> Option<Kind> {
    let w = word.to_lowercase().replace('é', "e");
    Some(match w.as_str() {
        "antenne" | "antenna" | "ant" => Kind::Antenna,
        "resistance" | "resistor" | "res" | "charge" => Kind::Resistor,
        "condensateur" | "capacitor" | "capacite" | "cap" => Kind::Capacitor,
        "inductance" | "inductor" | "bobine" | "self" => Kind::Inductor,
        "diode" | "schottky" => Kind::Diode,
        "source" | "pile" | "generateur" => Kind::Source,
        _ => return None,
    })
}

fn kind_from_name(name: &str) -> Option<Kind> {
    let n = name.to_uppercase();
    // « R1 », « C2 », « ANT » : un mot ordinaire commençant par R, C, L, D ou V n'est pas un composant.
    let numbered = (2..=6).contains(&n.len()) && n.chars().skip(1).all(|c| c.is_ascii_digit());
    if !(numbered || n.starts_with("ANT")) {
        return None;
    }
    Some(match n.chars().next()? {
        _ if n.starts_with("ANT") => Kind::Antenna,
        'R' => Kind::Resistor,
        'C' => Kind::Capacitor,
        'L' => Kind::Inductor,
        'D' => Kind::Diode,
        'V' => Kind::Source,
        _ => return None,
    })
}

fn node(word: &str) -> String {
    match word.to_lowercase().as_str() {
        "gnd" | "masse" | "0" => GROUND.into(),
        other => other.into(),
    }
}

/// Lit la liste ; les lignes illisibles sont signalées, pas devinées.
pub fn parse(text: &str) -> (Vec<Part>, Vec<String>) {
    let mut parts: Vec<Part> = Vec::new();
    let mut notes = Vec::new();
    for raw in text.lines() {
        let line = raw.trim().trim_start_matches(['-', '*', '•']).trim().trim_matches('`');
        if line.is_empty() || line.starts_with('#') || line.starts_with("//") {
            continue;
        }
        let words: Vec<&str> = line.split_whitespace().collect();
        let typed = words.get(1).and_then(|w| kind_of(w));
        let kind = typed.or_else(|| words.first().and_then(|n| kind_from_name(n)));
        let at = if typed.is_some() { 2 } else { 1 };
        let (Some(kind), Some(a), Some(b)) = (kind, words.get(at), words.get(at + 1)) else {
            notes.push(format!("Ligne ignorée (illisible) : {line}"));
            continue;
        };
        if parts.len() >= MAX_PARTS {
            notes.push(format!("Au-delà de {MAX_PARTS} composants, la suite est ignorée."));
            break;
        }
        let name: String = words[0].chars().take(12).collect();
        if parts.iter().any(|p| p.name == name) {
            notes.push(format!("Nom en double : {name}."));
        }
        let value: String = words[at + 2..].join(" ").chars().take(24).collect();
        parts.push(Part { name, kind, a: node(a), b: node(b), value });
    }
    (parts, notes)
}

/// « 10pF », « 2,5 nH », « 4k7 » → valeur en unités de base ; `None` pour une référence (HSMS2850).
pub fn value_of(text: &str) -> Option<f64> {
    let t: String = text.chars().filter(|c| !c.is_whitespace()).collect::<String>().replace(',', ".");
    let digits: String = t.chars().take_while(|c| c.is_ascii_digit() || *c == '.').collect();
    let rest = &t[digits.len()..];
    let mut chars = rest.chars();
    let scale = match chars.next() {
        Some('p') => 1e-12,
        Some('n') => 1e-9,
        Some('u' | 'µ' | 'μ') => 1e-6,
        Some('m') => 1e-3,
        Some('k' | 'K') => 1e3,
        Some('M') => 1e6,
        Some('G') => 1e9,
        _ => 1.0,
    };
    let after: String = chars.take_while(char::is_ascii_digit).collect();
    let number =
        if after.is_empty() || scale == 1.0 || digits.contains('.') { digits } else { format!("{digits}.{after}") };
    number.parse::<f64>().ok().map(|n| n * scale)
}

fn pretty(value: f64, unit: &str) -> String {
    let (scale, prefix) = [(1e9, "G"), (1e6, "M"), (1e3, "k"), (1.0, ""), (1e-3, "m"), (1e-6, "µ"), (1e-9, "n")]
        .into_iter()
        .find(|(s, _)| value >= *s)
        .unwrap_or((1e-12, "p"));
    format!("{:.2} {prefix}{unit}", value / scale).replace('.', ",")
}

/// Fautes visibles sans simulation.
fn checks(parts: &[Part], notes: &mut Vec<String>) {
    let mut uses: HashMap<&str, usize> = HashMap::new();
    for p in parts {
        if p.a == p.b {
            notes.push(format!("{} : ses deux bornes sont sur le même nœud (court-circuit).", p.name));
        }
        *uses.entry(&p.a).or_default() += 1;
        *uses.entry(&p.b).or_default() += 1;
    }
    let mut lone: Vec<&str> = uses.iter().filter(|(n, &c)| c == 1 && **n != GROUND).map(|(n, _)| *n).collect();
    lone.sort_unstable();
    for n in lone {
        notes.push(format!("Fil non relié : le nœud {n} n'a qu'une borne."));
    }
    if !parts.is_empty() && !uses.contains_key(GROUND) {
        notes.push("Aucune masse (nœud 0).".into());
    }
    let has = |k: Kind| parts.iter().any(|p| p.kind == k);
    if has(Kind::Antenna) {
        if !has(Kind::Diode) {
            notes.push("Pas de diode : le signal de l'antenne n'est pas redressé.".into());
        }
        if !has(Kind::Capacitor) {
            notes.push("Pas de condensateur de filtrage.".into());
        }
        if !has(Kind::Resistor) {
            notes.push("Pas de charge (résistance) en sortie.".into());
        }
    }
}

/// Résonances L-C et constantes de temps R-C : des ordres de grandeur, sans les parasites ni la diode.
fn computed(parts: &[Part], notes: &mut Vec<String>) {
    let valued = |k: Kind| parts.iter().filter(move |p| p.kind == k).filter_map(|p| Some((p, value_of(&p.value)?)));
    let shares = |x: &Part, y: &Part| [&x.a, &x.b].iter().any(|n| *n != GROUND && (**n == y.a || **n == y.b));
    let mut done = 0;
    for (l, lv) in valued(Kind::Inductor) {
        for (c, cv) in valued(Kind::Capacitor) {
            if shares(l, c) && lv > 0.0 && cv > 0.0 && done < 3 {
                let f = 1.0 / (2.0 * PI * (lv * cv).sqrt());
                notes.push(format!(
                    "Résonance {}-{} : f₀ = 1/(2π√LC) ≈ {} (indicatif).",
                    l.name,
                    c.name,
                    pretty(f, "Hz")
                ));
                done += 1;
            }
        }
    }
    for (r, rv) in valued(Kind::Resistor) {
        for (c, cv) in valued(Kind::Capacitor) {
            if (r.a == c.a && r.b == c.b) || (r.a == c.b && r.b == c.a) {
                notes.push(format!("Filtre {}-{} : τ = RC ≈ {}.", r.name, c.name, pretty(rv * cv, "s")));
            }
        }
    }
}

struct Text {
    x: f32,
    y: f32,
    text: String,
    centered: bool,
}

#[derive(Default)]
struct Drawing {
    lines: Vec<Vec<f32>>,
    dots: Vec<[f32; 2]>,
    texts: Vec<Text>,
}

impl Drawing {
    fn line(&mut self, points: &[(f32, f32)]) {
        self.lines.push(points.iter().flat_map(|&(x, y)| [x, y]).collect());
    }

    /// Symbole entre `from` (borne a) et `to` (borne b), horizontal ou vertical.
    fn symbol(&mut self, part: &Part, from: (f32, f32), to: (f32, f32)) {
        let length = (to.0 - from.0).hypot(to.1 - from.1);
        let (ux, uy) = ((to.0 - from.0) / length, (to.1 - from.1) / length);
        // (t le long de l'axe depuis le milieu, n en travers) → plan
        let at =
            |t: f32, n: f32| (from.0 + ux * (length / 2.0 + t) - uy * n, from.1 + uy * (length / 2.0 + t) + ux * n);
        let half = match part.kind {
            Kind::Capacitor => 5.0,
            Kind::Diode => 11.0,
            Kind::Antenna | Kind::Source => 16.0,
            _ => 24.0,
        };
        self.line(&[from, at(-half, 0.0)]);
        self.line(&[at(half, 0.0), to]);
        match part.kind {
            Kind::Resistor => {
                self.line(&[at(-24.0, -9.0), at(24.0, -9.0), at(24.0, 9.0), at(-24.0, 9.0), at(-24.0, -9.0)])
            }
            Kind::Capacitor => {
                self.line(&[at(-5.0, -15.0), at(-5.0, 15.0)]);
                self.line(&[at(5.0, -15.0), at(5.0, 15.0)]);
            }
            Kind::Inductor => {
                let hump = (0..4).flat_map(|i| {
                    (0..=6).map(move |s| {
                        let angle = std::f32::consts::PI * s as f32 / 6.0;
                        (-18.0 + 12.0 * i as f32 - 6.0 * angle.cos(), -9.0 * angle.sin())
                    })
                });
                let points: Vec<(f32, f32)> = hump.map(|(t, n)| at(t, n)).collect();
                self.line(&points);
            }
            Kind::Diode => {
                self.line(&[at(-11.0, -12.0), at(11.0, 0.0), at(-11.0, 12.0), at(-11.0, -12.0)]);
                let value = part.value.to_lowercase();
                if ["hsms", "bat", "sms", "schottky", "1n58"].iter().any(|k| value.contains(k)) {
                    // Schottky : la barre porte deux crochets.
                    self.line(&[
                        at(6.0, -8.0),
                        at(6.0, -13.0),
                        at(11.0, -13.0),
                        at(11.0, 13.0),
                        at(16.0, 13.0),
                        at(16.0, 8.0),
                    ]);
                } else {
                    self.line(&[at(11.0, -13.0), at(11.0, 13.0)]);
                }
            }
            Kind::Antenna | Kind::Source => {
                let circle: Vec<(f32, f32)> = (0..=24)
                    .map(|s| {
                        let angle = std::f32::consts::TAU * s as f32 / 24.0;
                        at(16.0 * angle.cos(), 16.0 * angle.sin())
                    })
                    .collect();
                self.line(&circle);
                if part.kind == Kind::Antenna {
                    self.line(&[at(-3.0, -8.0), at(-8.0, -4.0), at(0.0, 0.0), at(8.0, 4.0), at(3.0, 8.0)]);
                    // L'aérien, au-dessus de la borne la plus haute.
                    let (x, y) = if from.1 < to.1 { from } else { to };
                    self.line(&[(x, y), (x, y - 26.0)]);
                    self.line(&[(x - 14.0, y - 40.0), (x, y - 26.0), (x + 14.0, y - 40.0), (x - 14.0, y - 40.0)]);
                } else {
                    let plus = at(-7.0, 0.0);
                    self.texts.push(Text { x: plus.0, y: plus.1 + 4.0, text: "+".into(), centered: true });
                }
            }
        }
        let middle = at(0.0, 0.0);
        let label = format!("{} {}", part.name, part.value).trim().to_string();
        if uy.abs() > 0.5 {
            self.texts.push(Text { x: middle.0 + 20.0, y: middle.1 + 4.0, text: part.name.clone(), centered: false });
            if !part.value.is_empty() {
                let y = middle.1 + 20.0;
                self.texts.push(Text { x: middle.0 + 20.0, y, text: part.value.clone(), centered: false });
            }
        } else {
            self.texts.push(Text { x: middle.0, y: middle.1 - 20.0, text: label, centered: true });
        }
    }

    fn svg(&self, width: f32, height: f32) -> String {
        let mut out = format!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {width} {height}\" width=\"{width}\" height=\"{height}\">\n\
             <rect width=\"100%\" height=\"100%\" fill=\"white\"/>\n\
             <g fill=\"none\" stroke=\"black\" stroke-width=\"2\">\n"
        );
        for line in &self.lines {
            let points: Vec<String> = line.chunks(2).map(|p| format!("{:.1},{:.1}", p[0], p[1])).collect();
            let _ = writeln!(out, "<polyline points=\"{}\"/>", points.join(" "));
        }
        out.push_str("</g>\n<g font-family=\"sans-serif\" font-size=\"14\">\n");
        for [x, y] in &self.dots {
            let _ = writeln!(out, "<circle cx=\"{x:.1}\" cy=\"{y:.1}\" r=\"4\"/>");
        }
        for t in &self.texts {
            let anchor = if t.centered { "middle" } else { "start" };
            let text = t.text.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;");
            let _ = writeln!(out, "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"{anchor}\">{text}</text>", t.x, t.y);
        }
        out.push_str("</g>\n</svg>\n");
        out
    }
}

/// Nœuds (hors masse) de gauche à droite : depuis l'antenne ou la source, de proche en proche.
fn order(parts: &[Part]) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut out: Vec<String> = Vec::new();
    let sources = parts.iter().filter(|p| matches!(p.kind, Kind::Antenna | Kind::Source));
    for start in sources.chain(parts.iter()).flat_map(|p| [&p.a, &p.b]) {
        if start == GROUND || !seen.insert(start.clone()) {
            continue;
        }
        let mut next = out.len();
        out.push(start.clone());
        while next < out.len() {
            let here = out[next].clone();
            next += 1;
            for p in parts {
                let other = if p.a == here {
                    &p.b
                } else if p.b == here {
                    &p.a
                } else {
                    continue;
                };
                if other != GROUND && seen.insert(other.clone()) {
                    out.push(other.clone());
                }
            }
        }
    }
    out
}

fn layout(parts: &[Part]) -> (Drawing, f32, f32) {
    let nodes = order(parts);
    let index: HashMap<&str, usize> = nodes.iter().enumerate().map(|(i, n)| (n.as_str(), i)).collect();
    let shunt_node = |p: &Part| match (p.a.as_str(), p.b.as_str()) {
        (GROUND, GROUND) => None,
        (GROUND, n) | (n, GROUND) => index.get(n).copied(),
        _ => None,
    };
    // Colonnes : un nœud occupe autant de places qu'il a de composants vers la masse.
    let (mut first, mut last) = (Vec::new(), Vec::new());
    let mut x = 40.0;
    for i in 0..nodes.len() {
        let slots = parts.iter().filter(|p| shunt_node(p) == Some(i)).count().max(1);
        first.push(x);
        last.push(x + SLOT * (slots - 1) as f32);
        x = last[i] + GAP;
    }
    // Étages des composants en série : 0 entre voisins, plus haut s'il faut enjamber.
    let series: Vec<(usize, usize, usize)> = parts
        .iter()
        .enumerate()
        .filter_map(|(k, p)| {
            let (i, j) = (*index.get(p.a.as_str())?, *index.get(p.b.as_str())?);
            (i != j).then_some((k, i.min(j), i.max(j)))
        })
        .collect();
    let mut taken: Vec<(usize, usize, usize)> = Vec::new();
    let mut levels = HashMap::new();
    for &(k, i, j) in &series {
        let free = |level: usize| !taken.iter().any(|&(l, a, b)| l == level && a < j && i < b);
        let from = usize::from(j != i + 1);
        let level = (from..).find(|&l| free(l)).unwrap_or(from);
        taken.push((level, i, j));
        levels.insert(k, level);
    }
    let top = 70.0 + LEVEL * levels.values().copied().max().unwrap_or(0) as f32;
    let ground = top + HEIGHT;

    let mut d = Drawing::default();
    let mut bottoms: Vec<f32> = Vec::new();
    for i in 0..nodes.len() {
        let mut slot = first[i];
        for p in parts.iter().filter(|p| shunt_node(p) == Some(i)) {
            let (up, down) = ((slot, top), (slot, ground));
            let (from, to) = if p.a == GROUND { (down, up) } else { (up, down) };
            d.symbol(p, from, to);
            bottoms.push(slot);
            slot += SLOT;
        }
        if last[i] > first[i] {
            d.line(&[(first[i], top), (last[i], top)]);
        }
    }
    for &(k, i, j) in &series {
        let level = levels[&k];
        let y = top - LEVEL * level as f32;
        let (left, right) = (last[i], first[j]);
        if level > 0 {
            d.line(&[(left, top), (left, y)]);
            d.line(&[(right, top), (right, y)]);
        }
        let p = &parts[k];
        let (from, to) = if index[p.a.as_str()] == i { ((left, y), (right, y)) } else { ((right, y), (left, y)) };
        d.symbol(p, from, to);
    }
    // Points de jonction : là où trois fils au moins se rejoignent (un simple coude n'en a pas).
    for i in 0..nodes.len() {
        let mut x = first[i];
        for _ in parts.iter().filter(|p| shunt_node(p) == Some(i)) {
            let arrives = x <= first[i] && series.iter().any(|&(_, _, j)| j == i);
            let leaves = x >= last[i] && series.iter().any(|&(_, from, _)| from == i);
            let wires = 1 + [x > first[i], x < last[i], arrives, leaves].iter().filter(|&&w| w).count();
            if wires >= 3 {
                d.dots.push([x, top]);
            }
            x += SLOT;
        }
    }
    bottoms.sort_by(f32::total_cmp);
    if let (Some(&left), Some(&right)) = (bottoms.first(), bottoms.last()) {
        if right > left {
            d.line(&[(left, ground), (right, ground)]);
        }
        for &x in bottoms.iter().skip(1).take(bottoms.len().saturating_sub(2)) {
            d.dots.push([x, ground]);
        }
        d.line(&[(left, ground), (left, ground + 14.0)]);
        for (k, half) in [14.0, 9.0, 4.0].into_iter().enumerate() {
            let y = ground + 14.0 + 5.0 * k as f32;
            d.line(&[(left - half, y), (left + half, y)]);
        }
    }
    let width = last.last().copied().unwrap_or(0.0) + 110.0;
    (d, width, ground + 40.0)
}

/// Dessin, remarques et fichier SVG, en JSON pour l'application.
pub fn render(text: &str) -> Result<String, OellError> {
    let (parts, mut notes) = parse(text);
    if parts.is_empty() {
        return Err(OellError::InvalidArgument("aucun composant lisible dans le bloc « circuit »".into()));
    }
    checks(&parts, &mut notes);
    computed(&parts, &mut notes);
    let (d, width, height) = layout(&parts);
    let texts: Vec<_> = d.texts.iter().map(|t| json!({"x": t.x, "y": t.y, "t": t.text, "c": t.centered})).collect();
    Ok(json!({
        "width": width, "height": height, "lines": d.lines, "dots": d.dots, "texts": texts,
        "notes": notes, "svg": d.svg(width, height),
    })
    .to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    const RECTENNA: &str = "ANT1 antenne n1 0\nC1 condensateur n1 n2 10pF\nL1 inductance n2 0 2,5nH\n\
                            D1 diode n2 n3 HSMS2850\nC2 condensateur n3 0 100pF\nR1 resistance n3 0 10k";

    fn run(text: &str) -> serde_json::Value {
        serde_json::from_str(&render(text).unwrap()).unwrap()
    }

    #[test]
    fn a_rectenna_is_drawn_without_fault_and_computed() {
        let v = run(RECTENNA);
        let notes = v["notes"].to_string();
        assert!(!notes.contains("Fil non relié") && !notes.contains("Pas de"), "{notes}");
        assert!(notes.contains("L1-C1") && notes.contains("1,01 GHz"), "{notes}");
        assert!(notes.contains("R1-C2") && notes.contains("1,00 µs"), "{notes}");
        let svg = v["svg"].as_str().unwrap();
        assert!(svg.starts_with("<svg") && svg.contains("HSMS2850"));
        let (w, h) = (v["width"].as_f64().unwrap(), v["height"].as_f64().unwrap());
        for line in v["lines"].as_array().unwrap() {
            for p in line.as_array().unwrap().chunks(2) {
                let (x, y) = (p[0].as_f64().unwrap(), p[1].as_f64().unwrap());
                assert!(x >= 0.0 && x <= w && y >= 0.0 && y <= h, "{x},{y} hors de {w}×{h}");
            }
        }
    }

    #[test]
    fn simple_faults_are_reported() {
        let notes = run("ANT1 antenne n1 0\nC1 n1 n2 10pF\nceci n'est pas un composant")["notes"].to_string();
        for fault in ["le nœud n2", "Pas de diode", "Pas de charge", "Ligne ignorée"] {
            assert!(notes.contains(fault), "{fault} : {notes}");
        }
        assert!(render("rien").is_err());
    }

    #[test]
    fn values_are_read_with_their_prefix() {
        let close = |t: &str, v: f64| (value_of(t).unwrap() / v - 1.0).abs() < 1e-9;
        assert!(close("10pF", 10e-12) && close("2,5 nH", 2.5e-9) && close("4k7", 4700.0) && close("10 kΩ", 1e4));
        assert_eq!(value_of("HSMS2850"), None);
    }

    #[test]
    fn a_bridging_part_is_drawn_above() {
        let v = run("V1 source n1 0 5V\nR1 n1 n2 1k\nR2 n2 n3 1k\nR3 n1 n3 2k\nR4 n3 0 1k");
        assert!(v["texts"].to_string().contains("R3 2k"));
    }
}
