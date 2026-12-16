// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import java.time.Duration

plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.compose)
    alias(libs.plugins.kotlin.serialization)
}

android {
    namespace = "dev.tona.mobile"
    compileSdk = 36

    val releaseKeystorePath = System.getenv("TONA_ANDROID_KEYSTORE_PATH")?.takeIf { it.isNotBlank() }
    val releaseKeystorePassword = System.getenv("TONA_ANDROID_KEYSTORE_PASSWORD")?.takeIf { it.isNotBlank() }
    val releaseKeyAlias = System.getenv("TONA_ANDROID_KEY_ALIAS")?.takeIf { it.isNotBlank() }
    val releaseKeyPassword = System.getenv("TONA_ANDROID_KEY_PASSWORD")?.takeIf { it.isNotBlank() }
    val releaseSigningVars = listOf(releaseKeystorePath, releaseKeystorePassword, releaseKeyAlias, releaseKeyPassword)
    val hasAnyReleaseSigningVar = releaseSigningVars.any { it != null }
    val hasAllReleaseSigningVars = releaseSigningVars.all { it != null }
    if (hasAnyReleaseSigningVar && !hasAllReleaseSigningVars) {
        error(
            "Incomplete Android release signing configuration: set all of " +
                "TONA_ANDROID_KEYSTORE_PATH, TONA_ANDROID_KEYSTORE_PASSWORD, " +
                "TONA_ANDROID_KEY_ALIAS, and TONA_ANDROID_KEY_PASSWORD, or unset all for an unsigned build.",
        )
    }

    defaultConfig {
        applicationId = "com.tobiasnawa.tona.mobile"
        minSdk = 26
        targetSdk = 36
        versionCode = 1
        versionName = System.getenv("TONA_ANDROID_VERSION_NAME")?.takeIf { it.isNotBlank() } ?: "1.0.0"

        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
    }

    signingConfigs {
        if (hasAllReleaseSigningVars) {
            create("release") {
                val keystoreFile = file(requireNotNull(releaseKeystorePath))
                require(keystoreFile.isFile) {
                    "TONA_ANDROID_KEYSTORE_PATH does not point to an existing file: $releaseKeystorePath"
                }
                storeFile = keystoreFile
                storePassword = requireNotNull(releaseKeystorePassword)
                keyAlias = requireNotNull(releaseKeyAlias)
                keyPassword = requireNotNull(releaseKeyPassword)
                enableV1Signing = false
                enableV2Signing = true
                enableV3Signing = true
            }
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = true
            isShrinkResources = true
            // Never fall back to the debug keystore for release artifacts; produce an honest unsigned APK/AAB when unset.
            signingConfig = if (hasAllReleaseSigningVars) signingConfigs.getByName("release") else null
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro",
            )
        }
        debug {
            applicationIdSuffix = ".debug"
            versionNameSuffix = "-debug"
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    buildFeatures {
        compose = true
        buildConfig = true
    }

    // Reproducible F-Droid builds: strip proprietary Google Play dependency metadata block.
    dependenciesInfo {
        includeInApk = false
        includeInBundle = false
    }

    androidResources {
        localeFilters += listOf("en", "de")
    }

    // Keep both EN and DE resources in every Play Store AAB install so live in-app language switching works.
    bundle {
        language {
            enableSplit = false
        }
    }

    packaging {
        jniLibs {
            useLegacyPackaging = false
        }
        resources {
            excludes += "/META-INF/{AL2.0,LGPL2.1}"
        }
    }

    testOptions {
        unitTests {
            isIncludeAndroidResources = true
            isReturnDefaultValues = true
            all {
                // Use Google's Maven Central mirror so shared CI runners do not hit HTTP 429 from repo1.
                it.systemProperty(
                    "robolectric.dependency.repo.url",
                    "https://maven-central.storage-download.googleapis.com/maven2",
                )
                it.systemProperty("robolectric.dependency.repo.id", "google-maven-central-mirror")
                // A hung Robolectric test otherwise runs into the CI job limit without a name: log each test as it
                // starts, and stop the task well before the 25-minute job limit so Gradle reports what was running.
                it.testLogging.events("started", "failed")
                it.timeout.set(Duration.ofMinutes(18))
            }
        }
    }
}

dependencies {
    implementation(libs.androidx.core.ktx)
    implementation(libs.androidx.appcompat)
    implementation(libs.androidx.activity.compose)
    implementation(libs.androidx.lifecycle.runtime.ktx)
    implementation(libs.androidx.lifecycle.runtime.compose)
    implementation(libs.androidx.lifecycle.viewmodel.compose)

    implementation(platform(libs.androidx.compose.bom))
    implementation(libs.androidx.compose.ui)
    implementation(libs.androidx.compose.ui.graphics)
    implementation(libs.androidx.compose.ui.tooling.preview)
    implementation(libs.androidx.compose.foundation)
    implementation(libs.androidx.compose.material3)
    implementation(libs.androidx.compose.material3.window.size)
    implementation(libs.androidx.compose.material.icons.extended)
    implementation(libs.androidx.navigation.compose)

    implementation(libs.androidx.camera.core)
    implementation(libs.androidx.camera.camera2)
    implementation(libs.androidx.camera.lifecycle)
    implementation(libs.androidx.camera.view)

    implementation(libs.zxing.core)
    implementation(libs.androidx.biometric)

    implementation(libs.okhttp)
    implementation(libs.okhttp.sse)
    implementation(libs.kotlinx.serialization.json)
    implementation(libs.kotlinx.coroutines.android)

    debugImplementation(libs.androidx.compose.ui.tooling)
    debugImplementation(libs.androidx.compose.ui.test.manifest)
    testImplementation(libs.junit)
    testImplementation(platform(libs.androidx.compose.bom))
    testImplementation(libs.androidx.compose.ui.test.junit4)
    testImplementation(libs.robolectric)
    testImplementation(libs.kotlinx.coroutines.test)
}
