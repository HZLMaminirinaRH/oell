package com.oell.app.ui.screens

import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.heightIn
import com.oell.app.ui.components.FillHeight
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.unit.dp
import com.oell.app.OellRuntime
import com.oell.app.ui.components.GlassButton
import com.oell.app.ui.components.glass
import com.oell.app.ui.theme.OellColors
import com.oell.app.ui.theme.OellType
import com.oell.engine.SystemPrompts

/**
 * Mémoire : le texte que l'utilisateur veut voir respecté dans toutes les conversations. Il est ajouté au message système,
 * que le moteur ne supprime jamais, donc il reste valable même quand une longue conversation fait oublier ses débuts.
 */
@Composable
fun MemoryScreen(onBack: () -> Unit) {
    val saved = OellRuntime.profile
    var draft by rememberSaveable { mutableStateOf(saved) }
    val dirty = SystemPrompts.cleanProfile(draft) != saved

    Column(modifier = Modifier.fillMaxSize().safeDrawingPadding().padding(horizontal = 16.dp, vertical = 12.dp)) {
        PageHeader("Mémoire", "Vos connaissances. Toujours avec vous.", onBack)
        Spacer(Modifier.height(12.dp))

        BoxWithConstraints(modifier = Modifier.weight(1f)) {
        val viewport = maxHeight
        Column(
            modifier = Modifier.verticalScroll(rememberScrollState()).heightIn(min = viewport),
            verticalArrangement = FillHeight,
        ) {
            Column(modifier = Modifier.fillMaxWidth().glass(RoundedCornerShape(16.dp)).padding(18.dp)) {
                Text(text = "À retenir sur vous", style = OellType.cardTitle)
                Spacer(Modifier.height(6.dp))
                Text(
                    text = "Ce texte est ajouté au début de chaque conversation et n'est jamais oublié, même quand la " +
                        "conversation s'allonge. Indiquez votre pays, vos études, la langue voulue, ce qui doit toujours " +
                        "guider les réponses.",
                    style = OellType.body,
                )
                Spacer(Modifier.height(12.dp))
                OutlinedTextField(
                    value = draft,
                    onValueChange = { draft = it.take(SystemPrompts.MAX_PROFILE_CHARS) },
                    modifier = Modifier.fillMaxWidth(),
                    minLines = 4,
                    maxLines = 10,
                    placeholder = {
                        Text(
                            text = "Ex. : Étudiant en droit (L1) à Madagascar. Réponses en français, avec des exemples du droit malgache.",
                            color = OellColors.TextMuted,
                        )
                    },
                    shape = RoundedCornerShape(16.dp),
                    colors = OutlinedTextFieldDefaults.colors(
                        focusedTextColor = OellColors.TextPrimary,
                        unfocusedTextColor = OellColors.TextPrimary,
                        cursorColor = OellColors.Gold,
                        focusedBorderColor = OellColors.Gold,
                        unfocusedBorderColor = OellColors.Gold.copy(alpha = 0.4f),
                        focusedContainerColor = Color.Transparent,
                        unfocusedContainerColor = Color.Transparent,
                    ),
                )
                Spacer(Modifier.height(6.dp))
                Text(
                    text = "${draft.trim().length} / ${SystemPrompts.MAX_PROFILE_CHARS} caractères · ≈ ${(draft.trim().length + 3) / 4} jetons",
                    style = OellType.footer,
                )
                Spacer(Modifier.height(12.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                    GlassButton(
                        text = "Enregistrer",
                        onClick = {
                            OellRuntime.saveProfile(draft)
                            draft = OellRuntime.profile
                        },
                        enabled = dirty,
                    )
                    GlassButton(
                        text = "Effacer",
                        onClick = {
                            draft = ""
                            OellRuntime.saveProfile("")
                        },
                        enabled = draft.isNotEmpty() || saved.isNotEmpty(),
                    )
                }
                if (!dirty && saved.isNotEmpty()) {
                    Spacer(Modifier.height(8.dp))
                    Text(text = "Enregistré : pris en compte dès le prochain message.", style = OellType.footer)
                }
            }

            Column(modifier = Modifier.fillMaxWidth().glass(RoundedCornerShape(16.dp)).padding(18.dp)) {
                Text(text = "Résumé des longues conversations", style = OellType.cardTitle)
                Spacer(Modifier.height(6.dp))
                Text(
                    text = "Quand d'anciens échanges ne tiennent plus, le modèle les résume après sa réponse, " +
                        "si le téléphone n'est pas chaud. Cela prend quelques minutes et de la batterie.",
                    style = OellType.body,
                )
                Spacer(Modifier.height(8.dp))
                Text(
                    text = if (OellRuntime.summarizeLong) "État : activé" else "État : désactivé",
                    style = OellType.footer,
                )
                Spacer(Modifier.height(12.dp))
                GlassButton(
                    text = if (OellRuntime.summarizeLong) "Désactiver" else "Activer",
                    onClick = OellRuntime::toggleSummary,
                )
                if (OellRuntime.summary.isNotEmpty()) {
                    Spacer(Modifier.height(10.dp))
                    Text(text = OellRuntime.summary, style = OellType.footer)
                }
            }

            Column(modifier = Modifier.fillMaxWidth().glass(RoundedCornerShape(16.dp)).padding(18.dp)) {
                Text(text = "Souvenirs des conversations", style = OellType.cardTitle)
                Spacer(Modifier.height(6.dp))
                Text(
                    text = "Les échanges sont gardés dans l'application, sur ce téléphone. Dans une nouvelle " +
                        "conversation, les passages qui concernent votre question sont rappelés au modèle.",
                    style = OellType.body,
                )
                Spacer(Modifier.height(8.dp))
                Text(
                    text = (if (OellRuntime.remember) "État : activés" else "État : désactivés, rien n'est gardé") +
                        " · ≈ ${(OellRuntime.journalSize + 999) / 1000} Ko (1 000 000 de caractères au plus)",
                    style = OellType.footer,
                )
                Spacer(Modifier.height(12.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                    GlassButton(
                        text = if (OellRuntime.remember) "Désactiver" else "Activer",
                        onClick = OellRuntime::toggleRemember,
                    )
                    GlassButton(
                        text = "Tout oublier",
                        onClick = OellRuntime::forgetConversations,
                        enabled = OellRuntime.journalSize > 0,
                    )
                }
            }
        }
        }
    }
}
