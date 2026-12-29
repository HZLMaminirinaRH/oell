package com.oell.app.ui.screens

import androidx.compose.foundation.Image
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.asPaddingValues
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.coerceAtLeast
import androidx.compose.ui.unit.dp
import com.oell.app.R
import com.oell.app.ui.Routes
import com.oell.app.ui.art.HeroArt
import com.oell.app.ui.components.CopyrightFooter
import com.oell.app.ui.components.MenuCard
import com.oell.app.ui.theme.OellType

/**
 * Accueil. Le paysage et la sphère occupent tout l'espace que ne prennent pas le logo, l'accroche, les quatre cartes
 * (calées en bas) et le pied de page ; sur un écran trop court, le contenu défile et le paysage garde 200 dp.
 */
@Composable
fun HomeScreen(onNavigate: (String) -> Unit) {
    BoxWithConstraints(modifier = Modifier.fillMaxSize()) {
        val screenHeight = maxHeight
        val gap = 12.dp
        val sidePadding = 16.dp
        val cardWidth = (maxWidth - sidePadding * 2 - gap) / 2
        val cardHeight = maxOf(128.dp, cardWidth * 0.75f)
        val insets = WindowInsets.safeDrawing.asPaddingValues()
        // Hauteur de tout ce qui n'est pas le paysage : marge 12 + logo 72 + 10 + slogan 44 + accroche 48 + 16
        // + écart minimal 16 avant les cartes + cartes (2 rangées et 10 entre elles) + 16 + pied de page 40 + barres système.
        val fixedHeight = 12.dp + 72.dp + 10.dp + 48.dp + 52.dp + 16.dp + 16.dp + cardHeight * 2 + 10.dp + 16.dp + 44.dp +
            insets.calculateTopPadding() + insets.calculateBottomPadding()
        val heroHeight = (screenHeight - fixedHeight).coerceAtLeast(200.dp)

        Column(
            modifier = Modifier
                .fillMaxWidth()
                .verticalScroll(rememberScrollState())
                .heightIn(min = screenHeight)
                .safeDrawingPadding(),
            horizontalAlignment = Alignment.CenterHorizontally,
        ) {
            Spacer(Modifier.height(12.dp))
            Image(
                painter = painterResource(R.drawable.ic_oell_glyph),
                contentDescription = "OELL",
                modifier = Modifier.height(72.dp),
            )
            Spacer(Modifier.height(10.dp))
            Text(
                text = "INTELLIGENCE LOCALE\nPOUR UN MONDE RÉEL",
                style = OellType.slogan,
                textAlign = TextAlign.Center,
            )

            HeroArt(modifier = Modifier.fillMaxWidth().height(heroHeight))

            Text(
                text = "Votre esprit augmenté,\ndirectement sur votre appareil.",
                style = OellType.tagline,
                textAlign = TextAlign.Center,
            )
            Spacer(Modifier.height(16.dp))
            Spacer(Modifier.weight(1f))   // l'éventuel espace restant va au-dessus des cartes : elles restent en bas

            Row(
                modifier = Modifier.fillMaxWidth().padding(horizontal = sidePadding),
                horizontalArrangement = Arrangement.spacedBy(gap),
            ) {
                MenuCard("Conversation", null, R.drawable.ic_menu_chat, { onNavigate(Routes.CHAT) }, Modifier.weight(1f).height(cardHeight))
                MenuCard("Vision", "Reconnaissance", R.drawable.ic_menu_eye, { onNavigate(Routes.VISION) }, Modifier.weight(1f).height(cardHeight))
            }
            Spacer(Modifier.height(10.dp))
            Row(
                modifier = Modifier.fillMaxWidth().padding(horizontal = sidePadding),
                horizontalArrangement = Arrangement.spacedBy(gap),
            ) {
                MenuCard("Mémoire", "Cognitive", R.drawable.ic_menu_memory, { onNavigate(Routes.MEMORY) }, Modifier.weight(1f).height(cardHeight))
                MenuCard("Modèles", "GGUF", R.drawable.ic_menu_model, { onNavigate(Routes.MODELS) }, Modifier.weight(1f).height(cardHeight))
            }

            Spacer(Modifier.height(16.dp))
            // Bas à gauche : Copyright © <année> OELL v<version>
            CopyrightFooter(
                onCopyright = { onNavigate(Routes.COPYRIGHT) },
                modifier = Modifier.fillMaxWidth().padding(horizontal = sidePadding),
            )
        }
    }
}
