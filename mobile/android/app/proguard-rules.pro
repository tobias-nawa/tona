# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT

-keepattributes *Annotation*, InnerClasses
-dontnote kotlinx.serialization.**
-keepclassmembers class dev.tona.mobile.** {
    *** Companion;
}
-keepclasseswithmembers class dev.tona.mobile.** {
    kotlinx.serialization.KSerializer serializer(...);
}
# Compile-only ErrorProne annotations referenced in Tink bytecode (via androidx.security:security-crypto).
-dontwarn com.google.errorprone.annotations.CanIgnoreReturnValue
-dontwarn com.google.errorprone.annotations.CheckReturnValue
-dontwarn com.google.errorprone.annotations.Immutable
-dontwarn com.google.errorprone.annotations.RestrictedApi
