// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.ui.theme

import android.app.Activity
import android.content.Context
import android.content.ContextWrapper
import android.content.res.Configuration
import androidx.activity.compose.LocalActivityResultRegistryOwner
import androidx.activity.compose.LocalOnBackPressedDispatcherOwner
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.SideEffect
import androidx.compose.runtime.remember
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.sp
import androidx.core.view.WindowCompat
import dev.tona.mobile.data.AppLanguage
import dev.tona.mobile.data.AppThemeMode
import java.util.Locale

@Immutable
data class TonaColors(
    val isDark: Boolean,
    val shell: Color,
    val sheet: Color,
    val subpane: Color,
    val surface: Color,
    val hover: Color,
    val activeSoft: Color,
    val line: Color,
    val lineSubtle: Color,
    val lineStrong: Color,
    val ink: Color,
    val inkBody: Color,
    val inkSoft: Color,
    val muted: Color,
    val faint: Color,
    val cta: Color,
    val ctaInk: Color,
    val accent: Color,
    val danger: Color,
    val success: Color,
    val neutralCue: Color,
    val chart0: Color,
    val chart1: Color,
    val tunaBelly: Color,
)

val LightTonaColors = TonaColors(
    isDark = false,
    shell = Color(0xFFF2F4F7),
    sheet = Color(0xFFFFFFFF),
    subpane = Color(0xFFF8F9FB),
    surface = Color(0xFFEEF1F5),
    hover = Color(0xFFE6EBF2),
    activeSoft = Color(0xFFEEF4FA),
    line = Color(0xFFE4E8EF),
    lineSubtle = Color(0xFFEDF0F5),
    lineStrong = Color(0xFFC8D1DD),
    ink = Color(0xFF0F1722),
    inkBody = Color(0xFF1B2431),
    inkSoft = Color(0xFF394656),
    muted = Color(0xFF505D6D),
    faint = Color(0xFF546171),
    cta = Color(0xFF102A43),
    ctaInk = Color(0xFFFFFFFF),
    accent = Color(0xFF1270A8),
    danger = Color(0xFFB4231E),
    success = Color(0xFF1A6B42),
    neutralCue = Color(0xFF505D6D),
    chart0 = Color(0xFF102A43),
    chart1 = Color(0xFF1270A8),
    tunaBelly = Color(0xFFF4FBFF),
)

val DarkTonaColors = TonaColors(
    isDark = true,
    shell = Color(0xFF141518),
    sheet = Color(0xFF1C1D21),
    subpane = Color(0xFF18191D),
    surface = Color(0xFF25272D),
    hover = Color(0xFF2C2F37),
    activeSoft = Color(0xFF222C38),
    line = Color(0xFF2A2D35),
    lineSubtle = Color(0xFF24262E),
    lineStrong = Color(0xFF3B404C),
    ink = Color(0xFFE5E8EE),
    inkBody = Color(0xFFD6DBE3),
    inkSoft = Color(0xFFC4CBD6),
    muted = Color(0xFFA1ABB9),
    faint = Color(0xFF95A0B0),
    cta = Color(0xFF1D557A),
    ctaInk = Color(0xFFF3F7FA),
    accent = Color(0xFF64A8D8),
    danger = Color(0xFFE87A75),
    success = Color(0xFF63B389),
    neutralCue = Color(0xFFB8C0CC),
    chart0 = Color(0xFF64A8D8),
    chart1 = Color(0xFF8D98AA),
    tunaBelly = Color(0xFFEEF8FB),
)

object TunaBrandPalette {
    val Top = Color(0xFF38BDF8)
    val Mid = Color(0xFF22A6B3)
    val Fin = Color(0xFF177B88)
    val BellyLight = Color(0xFFF4FBFF)
    val BellyDark = Color(0xFFEEF8FB)
    val Eye = Color(0xFF0C1829)
}

val LocalTonaColors = staticCompositionLocalOf { LightTonaColors }

object TonaTheme {
    val colors: TonaColors
        @Composable get() = LocalTonaColors.current
}

private val TonaTypography = Typography(
    headlineSmall = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.SemiBold,
        fontSize = 20.sp,
        lineHeight = 26.sp,
        letterSpacing = (-0.4).sp,
    ),
    titleMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.SemiBold,
        fontSize = 16.sp,
        lineHeight = 22.sp,
        letterSpacing = (-0.2).sp,
    ),
    bodyLarge = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Normal,
        fontSize = 15.sp,
        lineHeight = 24.sp,
    ),
    bodyMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Normal,
        fontSize = 14.sp,
        lineHeight = 20.sp,
    ),
    labelMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Medium,
        fontSize = 12.sp,
        lineHeight = 16.sp,
    ),
)

@Composable
fun TonaAppTheme(
    themeMode: AppThemeMode,
    language: AppLanguage? = null,
    content: @Composable () -> Unit,
) {
    val dark = when (themeMode) {
        AppThemeMode.SYSTEM -> isSystemInDarkTheme()
        AppThemeMode.LIGHT -> false
        AppThemeMode.DARK -> true
    }
    val palette = if (dark) DarkTonaColors else LightTonaColors
    val m3Scheme = if (dark) {
        darkColorScheme(
            primary = palette.cta,
            onPrimary = palette.ctaInk,
            secondary = palette.accent,
            onSecondary = palette.ink,
            background = palette.shell,
            onBackground = palette.ink,
            surface = palette.sheet,
            onSurface = palette.ink,
            surfaceVariant = palette.surface,
            onSurfaceVariant = palette.muted,
            outline = palette.lineStrong,
            outlineVariant = palette.lineSubtle,
            error = palette.danger,
            secondaryContainer = palette.activeSoft,
            onSecondaryContainer = palette.accent,
        )
    } else {
        lightColorScheme(
            primary = palette.cta,
            onPrimary = palette.ctaInk,
            secondary = palette.accent,
            onSecondary = palette.ctaInk,
            background = palette.shell,
            onBackground = palette.ink,
            surface = palette.sheet,
            onSurface = palette.ink,
            surfaceVariant = palette.surface,
            onSurfaceVariant = palette.muted,
            outline = palette.lineStrong,
            outlineVariant = palette.lineSubtle,
            error = palette.danger,
            secondaryContainer = palette.activeSoft,
            onSecondaryContainer = palette.accent,
        )
    }
    val baseContext = LocalContext.current
    val baseConfig = LocalConfiguration.current
    val (effectiveContext, effectiveConfig) = remember(baseContext, baseConfig, language) {
        if (language == null) {
            baseContext to baseConfig
        } else {
            val locale = Locale.forLanguageTag(language.tag)
            val updated = Configuration(baseConfig).apply { setLocale(locale) }
            val localizedCtx = baseContext.createConfigurationContext(updated)
            localizedCtx to updated
        }
    }
    val baseActivityResultOwner = LocalActivityResultRegistryOwner.current
    val baseBackDispatcherOwner = LocalOnBackPressedDispatcherOwner.current
    val view = LocalView.current
    if (!view.isInEditMode) {
        SideEffect {
            val window = view.context.findActivity()?.window ?: return@SideEffect
            WindowCompat.getInsetsController(window, view).apply {
                isAppearanceLightStatusBars = !dark
                isAppearanceLightNavigationBars = !dark
            }
        }
    }
    val provided = buildList {
        add(LocalContext provides effectiveContext)
        add(LocalConfiguration provides effectiveConfig)
        add(LocalTonaColors provides palette)
        if (baseActivityResultOwner != null) {
            add(LocalActivityResultRegistryOwner provides baseActivityResultOwner)
        }
        if (baseBackDispatcherOwner != null) {
            add(LocalOnBackPressedDispatcherOwner provides baseBackDispatcherOwner)
        }
    }
    CompositionLocalProvider(*provided.toTypedArray()) {
        MaterialTheme(
            colorScheme = m3Scheme,
            typography = TonaTypography,
            content = content,
        )
    }
}

@Composable
fun ForceDarkSystemBars() {
    val view = LocalView.current
    val isThemeDark = TonaTheme.colors.isDark
    if (view.isInEditMode) return
    DisposableEffect(view, isThemeDark) {
        val window = view.context.findActivity()?.window
        val controller = window?.let { WindowCompat.getInsetsController(it, view) }
        controller?.isAppearanceLightStatusBars = false
        controller?.isAppearanceLightNavigationBars = false
        onDispose {
            controller?.isAppearanceLightStatusBars = !isThemeDark
            controller?.isAppearanceLightNavigationBars = !isThemeDark
        }
    }
}

private tailrec fun Context.findActivity(): Activity? = when (this) {
    is Activity -> this
    is ContextWrapper -> baseContext.findActivity()
    else -> null
}
