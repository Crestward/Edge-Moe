# Build llama-android.so for EdgeMoE Android app
# Run this script from project root: .\build_native.ps1

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "Building libllama-android.so for ARM64" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Set SDK path
$ANDROID_SDK = "C:\Users\oladi\AppData\Local\Android\Sdk"

# Find NDK
$ANDROID_NDK = "$ANDROID_SDK\ndk\29.0.14206865"
if (-not (Test-Path $ANDROID_NDK)) {
    Write-Host "ERROR: Android NDK not found at $ANDROID_NDK" -ForegroundColor Red
    Write-Host "Please install NDK via Android Studio SDK Manager" -ForegroundColor Yellow
    exit 1
}

Write-Host "[1/6] NDK found: $ANDROID_NDK" -ForegroundColor Green

# Find CMake
$CMAKE_PATH = "$ANDROID_SDK\cmake\4.1.2\bin\cmake.exe"
if (-not (Test-Path $CMAKE_PATH)) {
    # Try to find any CMake version
    $cmakeDirs = Get-ChildItem "$ANDROID_SDK\cmake" -Directory -ErrorAction SilentlyContinue
    if ($cmakeDirs) {
        $CMAKE_PATH = "$($cmakeDirs[0].FullName)\bin\cmake.exe"
    }
}

if (-not (Test-Path $CMAKE_PATH)) {
    Write-Host "ERROR: CMake not found in Android SDK" -ForegroundColor Red
    Write-Host "Please install CMake via Android Studio SDK Manager:" -ForegroundColor Yellow
    Write-Host "  Tools -> SDK Manager -> SDK Tools -> CMake" -ForegroundColor Yellow
    exit 1
}

Write-Host "[2/6] CMake found: $CMAKE_PATH" -ForegroundColor Green

# Navigate to JNI directory
Set-Location llama.cpp\examples\android-jni

# Create build directory
Write-Host "[3/6] Creating build directory..." -ForegroundColor Yellow
if (Test-Path build-android) {
    try {
        Remove-Item -Recurse -Force build-android -ErrorAction Stop
    } catch {
        Write-Host "WARNING: Could not delete build-android (may be in use). Cleaning contents..." -ForegroundColor Yellow
        Get-ChildItem build-android -Recurse -ErrorAction SilentlyContinue | Remove-Item -Force -Recurse -ErrorAction SilentlyContinue
    }
}
if (-not (Test-Path build-android)) {
    New-Item -ItemType Directory -Path build-android | Out-Null
}
Set-Location build-android

# Configure CMake
Write-Host "[4/6] Configuring CMake for Android ARM64..." -ForegroundColor Yellow
Write-Host "      (This may take 2-3 minutes)" -ForegroundColor Gray

& $CMAKE_PATH .. `
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK\build\cmake\android.toolchain.cmake" `
  -DANDROID_ABI=arm64-v8a `
  -DANDROID_PLATFORM=android-26 `
  -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_MAKE_PROGRAM="$ANDROID_NDK\prebuilt\windows-x86_64\bin\make.exe" `
  -G "Unix Makefiles"

if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: CMake configuration failed" -ForegroundColor Red
    exit 1
}

# Build
Write-Host "[5/6] Building native library..." -ForegroundColor Yellow
Write-Host "      (This may take 10-20 minutes on first build)" -ForegroundColor Gray

& $CMAKE_PATH --build . --config Release -j 4

if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: Build failed" -ForegroundColor Red
    exit 1
}

# Copy to Android project
Write-Host "[6/6] Copying library to Android project..." -ForegroundColor Yellow

$sourceLib = "libllama-android.so"
$targetDir = "..\..\..\..\android\app\src\main\jniLibs\arm64-v8a"

if (-not (Test-Path $sourceLib)) {
    Write-Host "ERROR: Built library not found: $sourceLib" -ForegroundColor Red
    exit 1
}

New-Item -ItemType Directory -Force -Path $targetDir | Out-Null
Copy-Item $sourceLib $targetDir -Force

$libSize = (Get-Item "$targetDir\libllama-android.so").Length / 1MB
Write-Host ""
Write-Host "========================================" -ForegroundColor Green
Write-Host "SUCCESS! Native library built" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Green
Write-Host "Library: $targetDir\libllama-android.so" -ForegroundColor White
Write-Host "Size: $([math]::Round($libSize, 2)) MB" -ForegroundColor White
Write-Host ""
Write-Host "Next steps:" -ForegroundColor Cyan
Write-Host "1. cd android" -ForegroundColor White
Write-Host "2. .\gradlew assembleDebug" -ForegroundColor White
Write-Host "3. adb install app\build\outputs\apk\debug\app-debug.apk" -ForegroundColor White
Write-Host ""

# Return to project root
Set-Location ..\..\..\..
