//! Erreurs typées du cœur oell. Chaque variante sait quelle exception Java la représente :
//! aucune erreur n'est avalée ni déguisée en « réponse du modèle ».

use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OellError {
    /// Argument invalide fourni par l'appelant (fd, taille, JSON, rôle, image…).
    InvalidArgument(String),
    /// Handle inconnu ou déjà libéré (moteur fermé).
    InvalidHandle,
    /// Aucun backend d'inférence (llama.cpp) n'est lié dans ce binaire.
    BackendNotLinked,
    /// Mémoire disponible sous le plancher de sécurité : on refuse plutôt que de se faire tuer par lmkd.
    InsufficientMemory { available_mb: u64, required_mb: u64 },
    /// Le prompt ne tient pas dans la fenêtre de contexte, même après élagage de l'historique.
    PromptTooLong { tokens: u32, budget: u32 },
    /// Erreur remontée par le backend d'inférence.
    Backend(String),
    /// État irrécupérable (le retour arrière a lui-même échoué) : il faut recréer le moteur.
    Poisoned,
}

impl OellError {
    /// Classe d'exception Java correspondante (chemin JNI).
    pub fn java_class(&self) -> &'static str {
        match self {
            Self::InvalidArgument(_) | Self::PromptTooLong { .. } => "java/lang/IllegalArgumentException",
            Self::BackendNotLinked => "java/lang/UnsupportedOperationException",
            Self::InvalidHandle | Self::InsufficientMemory { .. } | Self::Backend(_) | Self::Poisoned => {
                "java/lang/IllegalStateException"
            }
        }
    }
}

impl fmt::Display for OellError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidArgument(m) => write!(f, "argument invalide : {m}"),
            Self::InvalidHandle => write!(f, "moteur oell fermé ou handle inconnu"),
            Self::BackendNotLinked => write!(
                f,
                "backend d'inférence non lié : compilez oell_core avec llama.cpp (voir README, section « Backend »)"
            ),
            Self::InsufficientMemory { available_mb, required_mb } => {
                write!(f, "mémoire insuffisante : {available_mb} Mo disponibles, plancher de sécurité {required_mb} Mo")
            }
            Self::PromptTooLong { tokens, budget } => {
                write!(f, "prompt trop long : {tokens} tokens pour un budget de {budget}")
            }
            Self::Backend(m) => write!(f, "erreur du backend : {m}"),
            Self::Poisoned => write!(f, "moteur dans un état irrécupérable : le recréer"),
        }
    }
}

impl std::error::Error for OellError {}
