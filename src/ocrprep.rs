//! Prétraitement des photos de documents avant l'OCR (Tesseract) : correction de l'éclairage, puis redressement.
//!
//! Mesuré sur une image synthétique difficile (floue, ombrée, inclinée) : l'erreur de lecture passe d'environ 20 %
//! à 3 % avec la correction du fond. Le redressement seul apporte peu, la binarisation et l'agrandissement n'aident
//! pas : le module ne fait donc que ces deux étapes. Sans dépendance, il ne touche ni au moteur ni à llama.cpp.

use crate::error::OellError;

/// Plus petit côté accepté (en deçà, il n'y a pas de texte à lire).
pub const MIN_SIDE: usize = 32;
/// Nombre maximal de pixels accepté (≈ 48 Mpx) : borne l'allocation avant toute copie.
pub const MAX_PIXELS: usize = 48_000_000;

/// Niveau auquel le papier est ramené après correction du fond.
const PAPER: f32 = 235.0;
/// Plancher du fond estimé : évite d'amplifier le bruit d'une zone presque noire.
const MIN_BACKGROUND: f32 = 16.0;
/// Plus grand côté de la miniature qui sert à estimer le fond.
const BACKGROUND_SIDE: usize = 320;
/// Plus grand côté de la miniature qui sert à estimer l'inclinaison.
const SKEW_SIDE: usize = 800;
/// Inclinaison maximale cherchée, en degrés de part et d'autre.
const MAX_SKEW_DEG: f32 = 8.0;
/// En dessous de cet angle, l'image n'est pas tournée (évite un rééchantillonnage inutile).
const MIN_ROTATION_DEG: f32 = 0.2;
/// Nombre minimal de pixels d'encre pour qu'une inclinaison ait un sens.
const MIN_INK_PIXELS: usize = 200;

/// Résultat du prétraitement.
pub struct Prepared {
    /// Niveaux de gris, même taille que l'entrée.
    pub pixels: Vec<u8>,
    /// Inclinaison détectée puis corrigée, en degrés (positive : les lignes descendaient vers la droite).
    pub angle_deg: f32,
}

/// Vérifie les dimensions annoncées par l'appelant (avant toute allocation) et renvoie `(largeur, hauteur)`.
pub fn check_dims(width: i32, height: i32) -> Result<(usize, usize), OellError> {
    let w = usize::try_from(width).unwrap_or(0);
    let h = usize::try_from(height).unwrap_or(0);
    if w < MIN_SIDE || h < MIN_SIDE {
        return Err(OellError::InvalidArgument(format!("image de {width}×{height} px trop petite (≥ {MIN_SIDE})")));
    }
    match w.checked_mul(h) {
        Some(n) if n <= MAX_PIXELS => Ok((w, h)),
        _ => Err(OellError::InvalidArgument(format!("image de {width}×{height} px trop grande (≤ {MAX_PIXELS} px)"))),
    }
}

/// Corrige l'éclairage puis redresse le texte d'une photo en niveaux de gris (`width × height` octets, ligne par ligne).
pub fn prepare(gray: &[u8], width: usize, height: usize) -> Result<Prepared, OellError> {
    let too_big =
        || OellError::InvalidArgument(format!("image de {width}×{height} px trop grande (≤ {MAX_PIXELS} px)"));
    if width < MIN_SIDE || height < MIN_SIDE {
        return Err(OellError::InvalidArgument(format!("image de {width}×{height} px trop petite (≥ {MIN_SIDE})")));
    }
    let n = width.checked_mul(height).filter(|&n| n <= MAX_PIXELS).ok_or_else(too_big)?;
    if gray.len() != n {
        return Err(OellError::InvalidArgument(format!("{} octets reçus pour {width}×{height} px", gray.len())));
    }
    let flat = flatten(gray, width, height);
    let angle = estimate_skew(&flat, width, height);
    if angle.abs() < MIN_ROTATION_DEG {
        return Ok(Prepared { pixels: flat, angle_deg: 0.0 });
    }
    Ok(Prepared { pixels: rotate(&flat, width, height, angle), angle_deg: angle })
}

// ───────────────────────────── correction du fond ─────────────────────────────

/// Divise l'image par son fond (flou très large estimé sur une miniature) : le papier devient uniforme, l'encre reste
/// plus sombre que lui, les ombres portées disparaissent.
fn flatten(gray: &[u8], w: usize, h: usize) -> Vec<u8> {
    let long = w.max(h);
    let factor = long.div_ceil(BACKGROUND_SIDE);
    let (small, sw, sh) = downscale(gray, w, h, factor);
    let sigma = long as f32 / 12.0 / factor as f32;
    let background = gaussian_blur(&small, sw, sh, sigma);

    // pondérations horizontales de l'interpolation bilinéaire, calculées une seule fois
    let xs: Vec<(usize, usize, f32)> = (0..w).map(|x| lerp_axis(x, factor, sw)).collect();
    let mut out = vec![0u8; w * h];
    for (y, (row_out, row_in)) in out.chunks_exact_mut(w).zip(gray.chunks_exact(w)).enumerate() {
        let (y0, y1, ty) = lerp_axis(y, factor, sh);
        let top = &background[y0 * sw..(y0 + 1) * sw];
        let bottom = &background[y1 * sw..(y1 + 1) * sw];
        for ((o, &g), &(x0, x1, tx)) in row_out.iter_mut().zip(row_in).zip(&xs) {
            let upper = top[x0] + (top[x1] - top[x0]) * tx;
            let lower = bottom[x0] + (bottom[x1] - bottom[x0]) * tx;
            let bg = (upper + (lower - upper) * ty).max(MIN_BACKGROUND);
            *o = (f32::from(g) * PAPER / bg).clamp(0.0, 255.0) as u8;
        }
    }
    out
}

/// Position `i` (pixel pleine taille) dans la miniature : deux indices voisins et le poids du second.
fn lerp_axis(i: usize, factor: usize, small_len: usize) -> (usize, usize, f32) {
    let pos = ((i as f32 + 0.5) / factor as f32 - 0.5).clamp(0.0, (small_len - 1) as f32);
    let i0 = pos.floor() as usize;
    (i0, (i0 + 1).min(small_len - 1), pos - i0 as f32)
}

/// Réduit par moyenne de blocs `factor × factor` (les derniers blocs d'une ligne ou d'une colonne peuvent être plus
/// petits). Renvoie les pixels et la taille de la miniature.
fn downscale(src: &[u8], w: usize, h: usize, factor: usize) -> (Vec<f32>, usize, usize) {
    let (sw, sh) = (w.div_ceil(factor), h.div_ceil(factor));
    let mut sum = vec![0u32; sw * sh];
    let mut count = vec![0u32; sw * sh];
    for (y, row) in src.chunks_exact(w).take(h).enumerate() {
        let base = (y / factor) * sw;
        for (x, &v) in row.iter().enumerate() {
            let i = base + x / factor;
            sum[i] += u32::from(v);
            count[i] += 1;
        }
    }
    let pixels = sum.iter().zip(&count).map(|(&s, &c)| s as f32 / c.max(1) as f32).collect();
    (pixels, sw, sh)
}

/// Flou gaussien approché par trois flous « boîte » successifs (bords répétés).
fn gaussian_blur(src: &[f32], w: usize, h: usize, sigma: f32) -> Vec<f32> {
    // trois boîtes de rayon r donnent une variance de r (r + 1) : on résout r² + r = σ²
    let radius = (((4.0 * sigma * sigma + 1.0).sqrt() - 1.0) / 2.0).round().max(1.0) as usize;
    let mut a = src.to_vec();
    let mut b = vec![0.0f32; src.len()];
    let mut line_in = vec![0.0f32; h];
    let mut line_out = vec![0.0f32; h];
    for _ in 0..3 {
        for (row_in, row_out) in a.chunks_exact(w).zip(b.chunks_exact_mut(w)) {
            box_blur_line(row_in, row_out, radius);
        }
        for x in 0..w {
            for (y, v) in line_in.iter_mut().enumerate() {
                *v = b[y * w + x];
            }
            box_blur_line(&line_in, &mut line_out, radius);
            for (y, v) in line_out.iter().enumerate() {
                a[y * w + x] = *v;
            }
        }
    }
    a
}

/// Moyenne glissante de demi-largeur `radius`, les bords étant répétés.
fn box_blur_line(src: &[f32], dst: &mut [f32], radius: usize) {
    let last = src.len() - 1;
    let window = (2 * radius + 1) as f32;
    // fenêtre centrée sur 0 : `radius` copies du premier pixel, puis les pixels 0..=radius
    let mut sum = src[0] * radius as f32 + (0..=radius).map(|i| src[i.min(last)]).sum::<f32>();
    for (x, out) in dst.iter_mut().enumerate() {
        *out = sum / window;
        sum += src[(x + radius + 1).min(last)] - src[x.saturating_sub(radius)];
    }
}

// ───────────────────────────── redressement ─────────────────────────────

/// Inclinaison des lignes de texte, en degrés (positive : elles descendent vers la droite), par profil de projection :
/// l'angle qui rend les lignes le plus « nettes » (somme des carrés des comptes par ligne maximale) est le bon.
fn estimate_skew(flat: &[u8], w: usize, h: usize) -> f32 {
    let factor = w.max(h).div_ceil(SKEW_SIDE);
    let (small, sw, sh) = downscale(flat, w, h, factor);
    let threshold = otsu(&small);
    let ink: Vec<(f32, f32)> = small
        .iter()
        .enumerate()
        .filter(|&(_, &v)| v < threshold)
        .map(|(i, _)| ((i % sw) as f32, (i / sw) as f32))
        .collect();
    if ink.len() < MIN_INK_PIXELS {
        return 0.0;
    }
    // décalage qui garde toutes les coordonnées projetées positives pour |angle| ≤ MAX_SKEW_DEG + 1°
    let offset = sw as f32 * (MAX_SKEW_DEG + 1.0).to_radians().sin() + 1.0;
    let mut bins = vec![0u32; sh + 2 * offset.ceil() as usize + 2];

    let mut best = (0.0f32, 0u64);
    let mut angle = -MAX_SKEW_DEG;
    while angle <= MAX_SKEW_DEG {
        let score = skew_score(&ink, angle, offset, &mut bins);
        if score > best.1 {
            best = (angle, score);
        }
        angle += 0.5;
    }
    let centre = best.0;
    for step in -10..=10 {
        let candidate = centre + step as f32 * 0.05;
        let score = skew_score(&ink, candidate, offset, &mut bins);
        if score > best.1 {
            best = (candidate, score);
        }
    }
    best.0
}

/// Somme des carrés des comptes d'encre par « ligne » perpendiculaire à la direction candidate.
fn skew_score(ink: &[(f32, f32)], angle_deg: f32, offset: f32, bins: &mut [u32]) -> u64 {
    let (s, c) = angle_deg.to_radians().sin_cos();
    bins.fill(0);
    let top = bins.len() - 1;
    for &(x, y) in ink {
        let p = (y * c - x * s + offset).max(0.0) as usize;
        bins[p.min(top)] += 1;
    }
    bins.iter().map(|&b| u64::from(b) * u64::from(b)).sum()
}

/// Seuil d'Otsu d'une image dont les valeurs vont de 0 à 255 : les pixels strictement sous le seuil sont de l'encre.
fn otsu(pixels: &[f32]) -> f32 {
    let mut hist = [0u32; 256];
    for &v in pixels {
        hist[v.round().clamp(0.0, 255.0) as usize] += 1;
    }
    let total = pixels.len() as f64;
    let sum_all: f64 = hist.iter().enumerate().map(|(i, &c)| i as f64 * f64::from(c)).sum();
    let (mut weight_dark, mut sum_dark) = (0.0f64, 0.0f64);
    let (mut best_var, mut best_level) = (-1.0f64, 0usize);
    for (level, &count) in hist.iter().enumerate() {
        weight_dark += f64::from(count);
        if weight_dark == 0.0 {
            continue;
        }
        let weight_light = total - weight_dark;
        if weight_light == 0.0 {
            break;
        }
        sum_dark += level as f64 * f64::from(count);
        let diff = sum_dark / weight_dark - (sum_all - sum_dark) / weight_light;
        let variance = weight_dark * weight_light * diff * diff;
        if variance > best_var {
            best_var = variance;
            best_level = level;
        }
    }
    // « sous le seuil » : le niveau retenu est le dernier de la classe sombre, donc on vise juste au-dessus
    best_level as f32 + 1.0
}

/// Tourne l'image pour que les lignes inclinées de `angle_deg` deviennent horizontales (bilinéaire, bords répétés).
fn rotate(src: &[u8], w: usize, h: usize, angle_deg: f32) -> Vec<u8> {
    let (s, c) = angle_deg.to_radians().sin_cos();
    let (cx, cy) = ((w - 1) as f32 / 2.0, (h - 1) as f32 / 2.0);
    let (x_max, y_max) = ((w - 1) as f32, (h - 1) as f32);
    let at = |x: usize, y: usize| f32::from(src[y * w + x]);
    let mut out = vec![0u8; w * h];
    for (y, row) in out.chunks_exact_mut(w).enumerate() {
        let dy = y as f32 - cy;
        for (x, o) in row.iter_mut().enumerate() {
            let dx = x as f32 - cx;
            let sx = (cx + dx * c - dy * s).clamp(0.0, x_max);
            let sy = (cy + dx * s + dy * c).clamp(0.0, y_max);
            let (x0, y0) = (sx.floor() as usize, sy.floor() as usize);
            let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
            let (tx, ty) = (sx - x0 as f32, sy - y0 as f32);
            let upper = at(x0, y0) + (at(x1, y0) - at(x0, y0)) * tx;
            let lower = at(x0, y1) + (at(x1, y1) - at(x0, y1)) * tx;
            *o = (upper + (lower - upper) * ty).round().clamp(0.0, 255.0) as u8;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Page synthétique : papier clair, lignes de « mots » sombres suivant une pente de `slope_deg`, éclairage
    /// décroissant de `shade_left` (à gauche) à 1,0 (à droite).
    fn page(w: usize, h: usize, slope_deg: f32, shade_left: f32) -> Vec<u8> {
        let mut img = vec![230u8; w * h];
        let tan = slope_deg.to_radians().tan();
        for line in 0..10 {
            let base = 50.0 + 30.0 * line as f32;
            for word in 0..20 {
                let x0 = 25 + word * 22;
                for dx in 0..16 {
                    let x = x0 + dx;
                    let y_top = base + x as f32 * tan;
                    for dy in 0..9 {
                        let y = (y_top + dy as f32).round();
                        if y >= 0.0 && (y as usize) < h && x < w {
                            img[y as usize * w + x] = 40;
                        }
                    }
                }
            }
        }
        for row in img.chunks_exact_mut(w) {
            for (x, v) in row.iter_mut().enumerate() {
                let shade = shade_left + (1.0 - shade_left) * x as f32 / w as f32;
                *v = (f32::from(*v) * shade) as u8;
            }
        }
        img
    }

    #[test]
    fn dimensions_are_checked_before_any_allocation() {
        assert_eq!(check_dims(3000, 2250).unwrap(), (3000, 2250));
        assert!(check_dims(0, 100).is_err());
        assert!(check_dims(-5, 100).is_err());
        assert!(check_dims(31, 100).is_err());
        assert!(check_dims(100_000, 100_000).is_err());
        assert!(check_dims(i32::MAX, i32::MAX).is_err());
        assert!(prepare(&[0u8; 10], 100, 100).is_err(), "taille du tampon incohérente");
        assert!(prepare(&[], 100_000, 100_000).is_err());
    }

    #[test]
    fn uniform_image_stays_uniform_and_unrotated() {
        let flat = vec![180u8; 200 * 150];
        let out = prepare(&flat, 200, 150).unwrap();
        assert_eq!(out.angle_deg, 0.0);
        assert!(out.pixels.iter().all(|&v| (234..=236).contains(&v)), "fond ramené au niveau du papier");
    }

    #[test]
    fn illumination_gradient_is_removed() {
        let (w, h) = (480, 360);
        let img = page(w, h, 0.0, 0.45);
        let out = prepare(&img, w, h).unwrap();
        // marge haute, sans texte, loin des bords (la correction y est un peu moins précise) : le papier y varie
        // fortement avant, presque pas après
        let (left, right) = (5 * w + 80, 5 * w + 400);
        let before = (i32::from(img[right]) - i32::from(img[left])).abs();
        let after = (i32::from(out.pixels[right]) - i32::from(out.pixels[left])).abs();
        assert!(before > 60, "éclairage inégal au départ : {before}");
        assert!(after < 8, "éclairage corrigé : {after}");
        assert!(out.pixels[left] > 215 && out.pixels[right] > 215, "papier clair");
        // l'encre reste nettement plus sombre que le papier
        let ink = out.pixels.iter().filter(|&&v| v < 120).count();
        assert!(ink > 1000, "l'encre est conservée : {ink} pixels sombres");
    }

    #[test]
    fn skew_is_detected_with_the_right_sign_and_corrected() {
        for truth in [3.0f32, -4.5, 1.2] {
            let (w, h) = (480, 360);
            let img = page(w, h, truth, 1.0);
            let (small_angle, _) = (estimate_skew(&flatten(&img, w, h), w, h), ());
            assert!((small_angle - truth).abs() < 0.4, "inclinaison {truth}° estimée à {small_angle}°");
            let out = prepare(&img, w, h).unwrap();
            assert!((out.angle_deg - truth).abs() < 0.4);
            let after = estimate_skew(&out.pixels, w, h);
            assert!(after.abs() < 0.4, "après redressement : {after}° (départ {truth}°)");
        }
    }

    #[test]
    fn near_horizontal_text_is_not_resampled() {
        let (w, h) = (480, 360);
        let img = page(w, h, 0.0, 1.0);
        let out = prepare(&img, w, h).unwrap();
        assert_eq!(out.angle_deg, 0.0);
    }

    #[test]
    fn too_little_ink_means_no_rotation() {
        let (w, h) = (200, 150);
        let mut img = vec![230u8; w * h];
        for v in img.iter_mut().take(50) {
            *v = 20;
        }
        assert_eq!(prepare(&img, w, h).unwrap().angle_deg, 0.0);
    }

    #[test]
    fn otsu_separates_two_levels() {
        let mut px = vec![30.0f32; 400];
        px.extend(vec![220.0f32; 600]);
        let t = otsu(&px);
        assert!(t > 30.0 && t <= 220.0, "seuil {t}");
        let uniform = [100.0f32; 50];
        let t_uniform = otsu(&uniform);
        assert!(uniform.iter().all(|&v| v >= t_uniform), "image uniforme : aucune encre sous le seuil");
    }

    #[test]
    fn box_blur_keeps_constants_and_averages_edges() {
        let src = [7.0f32; 20];
        let mut dst = [0.0f32; 20];
        box_blur_line(&src, &mut dst, 3);
        assert!(dst.iter().all(|&v| (v - 7.0).abs() < 1e-4));
        let ramp: Vec<f32> = (0..10).map(|i| i as f32).collect();
        let mut out = vec![0.0f32; 10];
        box_blur_line(&ramp, &mut out, 1);
        assert!((out[5] - 5.0).abs() < 1e-4 && (out[0] - 1.0 / 3.0).abs() < 1e-4);
    }
}
