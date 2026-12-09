# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT

-keepattributes *Annotation*, InnerClasses
-dontnote kotlinx.serialization.**
-keepclassmembers class dev.tona.mobile.data.** {
    *** Companion;
}
-keepclasseswithmembers class dev.tona.mobile.data.** {
    kotlinx.serialization.KSerializer serializer(...);
}
