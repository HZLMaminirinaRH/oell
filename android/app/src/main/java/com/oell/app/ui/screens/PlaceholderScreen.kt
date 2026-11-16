package com.oell.app.ui.screens

import androidx.compose.foundation.Image
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.unit.dp
import com.oell.app.R
import com.oell.app.ui.components.glass
import com.oell.app.ui.theme.OellType

/** En-tête commun : flèche de retour, titre et sous-titre centrés (comme sur les maquettes). */
@Composable
fun PageHeader(title: String, subtitle: String, onBack: () -> Unit) {
    Row(modifier = Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
        Image(
            painter = painterResource(R.drawable.ic_arrow_back),
            contentDescription = "Retour",
            modifier = Modifier
                .size(44.dp)
                .clip(CircleShape)
                .clickable(role = Role.Button, onClick = onBack)
                .padding(10.dp),
        )
        Column(modifier = Modifier.weight(1f), horizontalAlignment = Alignment.CenterHorizontally) {
            Text(text = title, style = OellType.pageTitle)
            Text(text = subtitle, style = OellType.pageSubtitle)
        }
        Spacer(Modifier.size(44.dp))
    }
}

/** Écran à relier au moteur dans les étapes suivantes (conversation, vision, mémoire, modèles). */
@Composable
fun PlaceholderScreen(title: String, subtitle: String, onBack: () -> Unit) {
    Column(modifier = Modifier.fillMaxSize().safeDrawingPadding().padding(horizontal = 20.dp, vertical = 12.dp)) {
        PageHeader(title, subtitle, onBack)
        Spacer(Modifier.height(24.dp))
        Box(modifier = Modifier.fillMaxWidth().glass(RoundedCornerShape(16.dp)).padding(20.dp)) {
            Text(
                text = "Cet écran sera relié au moteur dans une prochaine étape.",
                style = OellType.body,
            )
        }
    }
}
