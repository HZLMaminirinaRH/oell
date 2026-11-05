//! Validation des images avant tout traitement et insertion des marqueurs média.
//! Le décodage et l'encodage visuels sont à la charge du backend (libmtmd).

use crate::error::OellError;
use crate::template::{Message, Role};

/// Marqueur par défaut de libmtmd (`mtmd_default_marker()`) : à lire dynamiquement côté backend.
pub const MEDIA_MARKER: &str = "<__media__>";
/// Nombre de tokens consommés par image (valeur indicative, à lire dans libmtmd).
pub const DEFAULT_IMAGE_TOKENS: u32 = 280;
pub const MAX_IMAGE_BYTES: usize = 8 * 1024 * 1024;
pub const MAX_IMAGES: usize = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageFormat {
    Jpeg,
    Png,
    Webp,
}

pub fn sniff(b: &[u8]) -> Option<ImageFormat> {
    if b.starts_with(&[0xFF, 0xD8, 0xFF]) {
        Some(ImageFormat::Jpeg)
    } else if b.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        Some(ImageFormat::Png)
    } else if b.len() >= 12 && &b[0..4] == b"RIFF" && &b[8..12] == b"WEBP" {
        Some(ImageFormat::Webp)
    } else {
        None
    }
}

pub fn validate_image(b: &[u8]) -> Result<ImageFormat, OellError> {
    if b.is_empty() {
        return Err(OellError::InvalidArgument("image vide".into()));
    }
    if b.len() > MAX_IMAGE_BYTES {
        return Err(OellError::InvalidArgument(format!(
            "image trop volumineuse : {} octets (max {MAX_IMAGE_BYTES})",
            b.len()
        )));
    }
    sniff(b).ok_or_else(|| OellError::InvalidArgument("format d'image non pris en charge (JPEG, PNG, WebP)".into()))
}

/// Préfixe le dernier message utilisateur d'un marqueur par image. À appeler **après**
/// `template::neutralize` (qui retire tout marqueur saisi par l'utilisateur).
pub fn attach_markers(msgs: &mut [Message], n_images: usize) -> Result<(), OellError> {
    if n_images == 0 {
        return Ok(());
    }
    if n_images > MAX_IMAGES {
        return Err(OellError::InvalidArgument(format!("{n_images} images fournies, maximum {MAX_IMAGES}")));
    }
    let last = msgs
        .iter_mut()
        .rev()
        .find(|m| m.role == Role::User)
        .ok_or_else(|| OellError::InvalidArgument("aucun message utilisateur pour porter l'image".into()))?;
    let markers = vec![MEDIA_MARKER; n_images].join("\n");
    last.content = format!("{markers}\n{}", last.content);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sniffs_known_formats() {
        assert_eq!(sniff(&[0xFF, 0xD8, 0xFF, 0xE0, 0]), Some(ImageFormat::Jpeg));
        assert_eq!(sniff(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0]), Some(ImageFormat::Png));
        assert_eq!(sniff(b"RIFF\x00\x00\x00\x00WEBPVP8 "), Some(ImageFormat::Webp));
        assert_eq!(sniff(b"GIF89a"), None);
    }

    #[test]
    fn validation_rejects_empty_oversized_and_unknown() {
        assert!(validate_image(&[]).is_err());
        assert!(validate_image(b"not an image").is_err());
        let mut big = vec![0xFF, 0xD8, 0xFF];
        big.resize(MAX_IMAGE_BYTES + 1, 0);
        assert!(validate_image(&big).is_err());
        assert_eq!(validate_image(&[0xFF, 0xD8, 0xFF, 0xE0]).unwrap(), ImageFormat::Jpeg);
    }

    #[test]
    fn markers_go_on_last_user_message_only() {
        let mut msgs = vec![
            Message { role: Role::User, content: "avant".into() },
            Message { role: Role::Assistant, content: "ok".into() },
            Message { role: Role::User, content: "décris".into() },
        ];
        attach_markers(&mut msgs, 1).unwrap();
        assert_eq!(msgs[2].content, "<__media__>\ndécris");
        assert_eq!(msgs[0].content, "avant");
        assert!(attach_markers(&mut msgs, 2).is_err());
        assert!(attach_markers(&mut [], 1).is_err());
    }
}
