package com.oell.app.ui.components

import androidx.annotation.DrawableRes
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Shape
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import com.oell.app.R
import com.oell.app.ui.theme.OellColors
import com.oell.app.ui.theme.OellType

/**
 * Effet « verre doré sur ébène » : remplissage à transparence alternée (haute, basse, haute) et filet doré
 * dont l'opacité alterne le long de la diagonale. Pas de flou d'arrière-plan : il n'existe pas dans Compose
 * avant Android 12 (le minSdk est 30), et le paysage derrière est déjà adouci.
 */
object GlassBrushes {
    val fill: Brush = Brush.verticalGradient(
        0f to OellColors.Gold.copy(alpha = 0.16f),
        0.45f to OellColors.Ebony.copy(alpha = 0.38f),
        1f to OellColors.Gold.copy(alpha = 0.12f),
    )
    val border: Brush = Brush.linearGradient(
        0f to OellColors.GoldLight.copy(alpha = 0.85f),
        0.35f to OellColors.Gold.copy(alpha = 0.25f),
        0.65f to OellColors.GoldLight.copy(alpha = 0.45f),
        1f to OellColors.Gold.copy(alpha = 0.80f),
    )
}

fun Modifier.glass(shape: Shape = RoundedCornerShape(14.dp)): Modifier =
    this
        .clip(shape)
        .background(brush = GlassBrushes.fill, shape = shape)
        .border(width = 1.dp, brush = GlassBrushes.border, shape = shape)

/** Carte du menu d'accueil : icône, titre, sous-titre éventuel, le tout centré comme sur la maquette. */
@Composable
fun MenuCard(
    title: String,
    subtitle: String?,
    @DrawableRes icon: Int,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
) {
    Column(
        modifier = modifier
            .glass(RoundedCornerShape(14.dp))
            .clickable(role = Role.Button, onClick = onClick)
            .padding(horizontal = 8.dp, vertical = 8.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.Center,
    ) {
        Image(painter = painterResource(icon), contentDescription = null, modifier = Modifier.size(30.dp))
        Spacer(Modifier.height(6.dp))
        Text(text = title, style = OellType.cardTitle, textAlign = TextAlign.Center)
        if (subtitle != null) {
            Text(text = subtitle, style = OellType.cardSubtitle, textAlign = TextAlign.Center)
        }
    }
}

/** Bouton principal « Commencer → » : pastille dorée translucide, texte crème, flèche fine à droite. */
@Composable
fun StartButton(text: String, onClick: () -> Unit, modifier: Modifier = Modifier) {
    val shape = RoundedCornerShape(50)
    Row(
        modifier = modifier
            .clip(shape)
            .background(
                brush = Brush.horizontalGradient(
                    0f to OellColors.Gold.copy(alpha = 0.55f),
                    0.5f to OellColors.Amber.copy(alpha = 0.38f),
                    1f to OellColors.Gold.copy(alpha = 0.55f),
                ),
                shape = shape,
            )
            .border(width = 1.2.dp, brush = GlassBrushes.border, shape = shape)
            .clickable(role = Role.Button, onClick = onClick)
            .padding(horizontal = 24.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Spacer(Modifier.weight(1f))
        Text(text = text, style = OellType.button)
        Spacer(Modifier.weight(1f))
        Image(painter = painterResource(R.drawable.ic_arrow_right), contentDescription = null, modifier = Modifier.size(22.dp))
    }
}
