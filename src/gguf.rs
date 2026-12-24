//! Lecture des seules métadonnées GGUF utiles pour vérifier qu'un projecteur mmproj convient au modèle, avant
//! de le charger. Tout écart de format rend « inconnu » : libmtmd reste alors seul juge.

use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::os::fd::{AsFd, OwnedFd};
use std::os::unix::fs::FileExt;

use crate::error::OellError;

const MAX_KEYS: u64 = 4096;
const MAX_STRING: u64 = 1 << 16;

/// Métadonnées d'un modèle ou d'un projecteur ; `None` quand la clé est absente.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Meta {
    pub architecture: Option<String>,
    pub embedding_length: Option<u64>,
    pub projector_type: Option<String>,
    pub projection_dim: Option<u64>,
}

/// Lit sans déplacer la position du descripteur, que le moteur utilisera ensuite.
struct At {
    file: File,
    pos: u64,
}

impl Read for At {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.file.read_at(buf, self.pos)?;
        self.pos += n as u64;
        Ok(n)
    }
}

impl Seek for At {
    fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
        let pos = match to {
            SeekFrom::Start(p) => Some(p),
            SeekFrom::Current(d) => self.pos.checked_add_signed(d),
            SeekFrom::End(d) => self.file.metadata()?.len().checked_add_signed(d),
        };
        self.pos = pos.ok_or(io::ErrorKind::InvalidInput)?;
        Ok(self.pos)
    }
}

fn bytes<const N: usize>(r: &mut impl Read) -> io::Result<[u8; N]> {
    let mut b = [0; N];
    r.read_exact(&mut b)?;
    Ok(b)
}

fn u32_of(r: &mut impl Read) -> io::Result<u32> {
    bytes(r).map(u32::from_le_bytes)
}

fn u64_of(r: &mut impl Read) -> io::Result<u64> {
    bytes(r).map(u64::from_le_bytes)
}

fn string(r: &mut impl Read) -> io::Result<String> {
    let len = u64_of(r)?;
    if len > MAX_STRING {
        return Err(io::ErrorKind::InvalidData.into());
    }
    let mut b = vec![0; len as usize];
    r.read_exact(&mut b)?;
    Ok(String::from_utf8_lossy(&b).into_owned())
}

/// Taille d'une valeur de type fixe (codes GGUF) ; `None` pour les chaînes, tableaux et codes inconnus.
fn width(kind: u32) -> Option<u64> {
    match kind {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

fn skip<R: Read + Seek>(r: &mut BufReader<R>, n: u64) -> io::Result<()> {
    r.seek_relative(i64::try_from(n).map_err(|_| io::ErrorKind::InvalidData)?)
}

fn skip_value<R: Read + Seek>(r: &mut BufReader<R>, kind: u32) -> io::Result<()> {
    if let Some(w) = width(kind) {
        return skip(r, w);
    }
    match kind {
        8 => {
            let len = u64_of(r)?;
            skip(r, len)
        }
        9 => {
            let (inner, count) = (u32_of(r)?, u64_of(r)?);
            match width(inner) {
                Some(w) => skip(r, w.saturating_mul(count)),
                None if inner == 8 => (0..count).try_for_each(|_| skip_value(r, 8)),
                None => Err(io::ErrorKind::InvalidData.into()),
            }
        }
        _ => Err(io::ErrorKind::InvalidData.into()),
    }
}

fn parse(file: File, meta: &mut Meta) -> io::Result<()> {
    let mut r = BufReader::new(At { file, pos: 0 });
    if &bytes::<4>(&mut r)? != b"GGUF" || u32_of(&mut r)? < 2 {
        return Ok(());
    }
    let _tensors = u64_of(&mut r)?;
    let keys = u64_of(&mut r)?.min(MAX_KEYS);
    for _ in 0..keys {
        let key = string(&mut r)?;
        let kind = u32_of(&mut r)?;
        let length = key.ends_with(".embedding_length") && !key.starts_with("clip.");
        let number = length || key == "clip.vision.projection_dim";
        let text =
            matches!(key.as_str(), "general.architecture" | "clip.projector_type" | "clip.vision.projector_type");
        if text && kind == 8 {
            let value = string(&mut r)?;
            if key == "general.architecture" {
                meta.architecture = Some(value);
            } else {
                meta.projector_type = Some(value);
            }
        } else if number && matches!(kind, 4 | 10) {
            let value = if kind == 4 { u64::from(u32_of(&mut r)?) } else { u64_of(&mut r)? };
            if length {
                meta.embedding_length = Some(value);
            } else {
                meta.projection_dim = Some(value);
            }
        } else {
            skip_value(&mut r, kind)?;
        }
    }
    Ok(())
}

/// Métadonnées lisibles du fichier (ce qui précède une éventuelle erreur de lecture est gardé).
pub fn read_meta(fd: &OwnedFd) -> Meta {
    let mut meta = Meta::default();
    if let Ok(copy) = fd.as_fd().try_clone_to_owned() {
        if let Err(e) = parse(File::from(copy), &mut meta) {
            log::debug!("[oell] métadonnées GGUF incomplètes : {e}");
        }
    }
    meta
}

/// Refuse un projecteur visiblement destiné à un autre modèle. Limité aux Gemma ; une clé absente ne bloque rien.
pub fn check_projector(model: &Meta, projector: &Meta) -> Result<(), OellError> {
    let Some(arch) = model.architecture.as_deref().filter(|a| a.starts_with("gemma")) else {
        return Ok(());
    };
    let refuse = |why: String| {
        Err(OellError::InvalidArgument(format!(
            "ce projecteur mmproj ne correspond pas au modèle ({why}). Choisissez le mmproj publié avec ce modèle."
        )))
    };
    if let Some(kind) = projector.projector_type.as_deref() {
        let same_family = match arch {
            "gemma3" => kind == "gemma3",
            "gemma3n" => kind.starts_with("gemma3n"),
            a if a.starts_with("gemma4") => kind.starts_with("gemma4"),
            _ => true,
        };
        if !same_family {
            return refuse(format!("projecteur « {kind} », modèle « {arch} »"));
        }
    }
    match (model.embedding_length, projector.projection_dim) {
        (Some(m), Some(p)) if p > 0 && m != p => refuse(format!("dimension {p}, le modèle attend {m}")),
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn put(out: &mut Vec<u8>, s: &str) {
        out.extend((s.len() as u64).to_le_bytes());
        out.extend(s.as_bytes());
    }

    fn file(pairs: &[(&str, u32, Vec<u8>)]) -> OwnedFd {
        let mut out = b"GGUF".to_vec();
        out.extend(3u32.to_le_bytes());
        out.extend(0u64.to_le_bytes());
        out.extend((pairs.len() as u64).to_le_bytes());
        for (key, kind, value) in pairs {
            put(&mut out, key);
            out.extend(kind.to_le_bytes());
            out.extend(value);
        }
        crate::testutil::temp_fd(&out)
    }

    fn text(s: &str) -> Vec<u8> {
        let mut v = Vec::new();
        put(&mut v, s);
        v
    }

    fn meta(arch: &str, n: Option<u64>, kind: Option<&str>, dim: Option<u64>) -> Meta {
        Meta {
            architecture: Some(arch.into()),
            embedding_length: n,
            projector_type: kind.map(Into::into),
            projection_dim: dim,
        }
    }

    #[test]
    fn reads_the_keys_and_skips_the_others() {
        let mut tokens = 8u32.to_le_bytes().to_vec();
        tokens.extend(2u64.to_le_bytes());
        tokens.extend([text("a"), text("bb")].concat());
        let fd = file(&[
            ("general.architecture", 8, text("gemma4")),
            ("tokenizer.ggml.tokens", 9, tokens),
            ("gemma4.embedding_length", 4, 2560u32.to_le_bytes().to_vec()),
            ("clip.vision.embedding_length", 4, 768u32.to_le_bytes().to_vec()),
            ("clip.vision.projector_type", 8, text("gemma4v")),
            ("clip.vision.projection_dim", 4, 2560u32.to_le_bytes().to_vec()),
        ]);
        assert_eq!(read_meta(&fd), meta("gemma4", Some(2560), Some("gemma4v"), Some(2560)));
    }

    #[test]
    fn a_truncated_file_is_unknown_not_an_error() {
        let fd = file(&[("general.architecture", 8, 500u64.to_le_bytes().to_vec())]);
        assert_eq!(read_meta(&fd), Meta::default());
    }

    #[test]
    fn projector_must_match_family_and_size() {
        let e4b = meta("gemma4", Some(2560), None, None);
        let small = meta("gemma3", Some(1152), None, None);
        let ok = meta("clip", None, Some("gemma4v"), Some(2560));
        let other = meta("clip", None, Some("gemma3"), Some(2560));
        assert!(check_projector(&e4b, &ok).is_ok());
        assert!(check_projector(&e4b, &other).is_err(), "même dimension, autre famille");
        assert!(check_projector(&small, &ok).is_err());
        assert!(check_projector(&small, &other).is_err(), "bonne famille, autre taille");
        assert!(check_projector(&e4b, &Meta::default()).is_ok());
        assert!(check_projector(&Meta::default(), &ok).is_ok());
    }
}
