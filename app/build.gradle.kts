// app/build.gradle.kts
plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "com.omnivoice.agent"
    compileSdk = 34

    defaultConfig {
        applicationId = "com.omnivoice.agent"
        minSdk = 26
        targetSdk = 34
        versionCode = 1
        versionName = "1.0"

        // Universal APK: all ABI splits
        ndk {
            abiFilters += listOf("armeabi-v7a", "arm64-v8a", "x86", "x86_64")
        }
    }

    // ABI split: generates app-arm64-v8a-debug.apk, app-armeabi-v7a-debug.apk, etc.
    splits {
        abi {
            enable = true
            reset()
            include("armeabi-v7a", "arm64-v8a", "x86", "x86_64")
            universalApk = false
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            proguardFiles += getDefaultProguardFile("proguard-android-optimize.txt")
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }

    sourceSets {
        getByName("main") {
            java.srcDirs("src/main/java")
            res.srcDirs("src/main/res")
            assets.srcDirs("src/main/assets")
        }
    }
}

dependencies {
    // AndroidX / Kotlin
    implementation("androidx.core:core-ktx:1.12.0")
    implementation("org.jetbrains.kotlin:kotlin-stdlib:1.9.22")

    // Accessibility Services (UI Orchestrator)
    implementation("androidx.appcompat:appcompat:1.6.1")
    implementation("com.google.android.material:material:1.11.0")

    // Multi-model runner (virtual machine handle). Real models load from assets.
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.7.3")

    // SQLite for self-improving local memory
    implementation("androidx.sqlite:sqlite:2.4.0")

    // File-based PDF / Sheet injection libraries (bundled native libs or CDN at runtime)
    implementation("com.google.guava:guava:33.2.1-android")

    // Network (local cache only)
    implementation("com.squareup.okhttp3:okhttp:4.12.0")
    implementation("com.squareup.moshi:moshi:1.15.0")
    implementation("com.squareup.moshi:moshi-kotlin:1.15.0")

    // Audio recording
    implementation("androidx.media:media:1.7.0")
}
