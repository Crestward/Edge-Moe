# EdgeMoE ProGuard Rules

# Keep MLC LLM native methods
-keep class ai.mlc.** { *; }
-keepclassmembers class ai.mlc.** { *; }

# Keep Kotlin coroutines
-keepnames class kotlinx.coroutines.internal.MainDispatcherFactory {}
-keepnames class kotlinx.coroutines.CoroutineExceptionHandler {}
-keepclassmembernames class kotlinx.** {
    volatile <fields>;
}

# Keep LlamaAndroid class from obfuscation (required for JNI)
-keep class com.edgemoe.LlamaAndroid { *; }
-keepclassmembers class com.edgemoe.LlamaAndroid { *; }

# Keep native methods
-keepclasseswithmembernames class * {
    native <methods>;
}

# Keep custom view classes
-keep public class * extends android.view.View {
    public <init>(android.content.Context);
    public <init>(android.content.Context, android.util.AttributeSet);
    public <init>(android.content.Context, android.util.AttributeSet, int);
}

# Keep Parcelables
-keep class * implements android.os.Parcelable {
    public static final android.os.Parcelable$Creator *;
}

# Suppress warnings
-dontwarn kotlinx.coroutines.flow.**
