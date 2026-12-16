# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# The Windows build environment of the CI jobs that build with MSVC or Clang HIP (tests.yml: engine-windows,
# engine-windows-cuda, release-build-windows; release.yml: build-windows, build-windows-hip): MSVC (vcvars64) and
# OpenSSL put into the environment of the following steps through GITHUB_ENV and GITHUB_PATH, with -Cuda the pinned
# CUDA toolkit 13.5.0, and with -Hip the pinned AMD ROCm 7.2.1 core and devel SDK wheels. One place for the pins.
#
#   pwsh scripts/ci-windows-toolchain.ps1 [-Cuda] [-Hip] [-NoOpenSSL]
#
# -NoOpenSSL: the release jobs build OpenSSL from the pinned tarball (scripts/ci-openssl-windows.sh) instead.
param([switch]$Cuda, [switch]$Hip, [switch]$NoOpenSSL)
$ErrorActionPreference = 'Stop'
$env:CUDA_REDIST = 'https://developer.download.nvidia.com/compute/cuda/redist'

$ErrorActionPreference = 'Stop'
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$vsPath = (& $vswhere -latest -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath).Trim()
if (-not $vsPath) { throw 'Visual Studio C++ build tools not found' }
$vcvars = Join-Path $vsPath 'VC\Auxiliary\Build\vcvars64.bat'
if (-not (Test-Path $vcvars)) { throw "vcvars64.bat not found at $vcvars" }

# ROCm 7.2.1 clang 22 cannot compile HIP against the MSVC 14.52 STL (VS 2026): its <cmath> declares isgreater and
# friends as host-device builtins and clashes with clang's HIP math wrappers. The HIP build uses the 14.44 toolset (VS 2022
# 17.14), side by side with the newer one, which is also what the maintainer's Windows machine builds with.
$vcArgs = ''
if ($Hip) {
  $hipTools = '14.44'
  $msvcRoot = Join-Path $vsPath 'VC\Tools\MSVC'
  if (-not (Get-ChildItem -Path $msvcRoot -Directory -Filter "$hipTools.*" -ErrorAction SilentlyContinue)) {
    Write-Host "MSVC toolsets present: $((Get-ChildItem -Path $msvcRoot -Directory | Select-Object -ExpandProperty Name) -join ', ')"
    $setup = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\setup.exe'
    & $setup modify --installPath $vsPath --add Microsoft.VisualStudio.Component.VC.14.44.17.14.x86.x64 --quiet --norestart --noUpdateInstaller
    if ($LASTEXITCODE -ne 0 -and $LASTEXITCODE -ne 3010) { throw "adding the MSVC $hipTools toolset failed ($LASTEXITCODE)" }
    if (-not (Get-ChildItem -Path $msvcRoot -Directory -Filter "$hipTools.*" -ErrorAction SilentlyContinue)) { throw "MSVC $hipTools toolset missing after the install" }
  }
  $vcArgs = " -vcvars_ver=$hipTools"
}
$env:_TONA_VCVARS = $vcvars
$env:_TONA_VCARGS = $vcArgs
$oldPath = @($env:PATH -split ';' | Where-Object { $_ })
$lines = & cmd.exe /d /c 'call "%_TONA_VCVARS%"%_TONA_VCARGS% >nul && set'
if ($LASTEXITCODE -ne 0) { throw "vcvars64.bat failed ($LASTEXITCODE)" }
foreach ($line in $lines) {
  $eq = $line.IndexOf('=')
  if ($eq -le 0) { continue }
  $k = $line.Substring(0, $eq)
  $v = $line.Substring($eq + 1)
  if ($k -eq '_TONA_VCVARS' -or $k -eq '_TONA_VCARGS' -or $k -ieq 'PROMPT') { continue }
  if ($k -ieq 'PATH') {
    $newDirs = @($v -split ';' | Where-Object { $_ -and ($oldPath -notcontains $_) })
    [array]::Reverse($newDirs)
    foreach ($d in $newDirs) { $d | Out-File -FilePath $env:GITHUB_PATH -Encoding utf8 -Append }
  } elseif ([Environment]::GetEnvironmentVariable($k) -ne $v -and $v -notmatch '[\r\n]') {
    "$k=$v" | Out-File -FilePath $env:GITHUB_ENV -Encoding utf8 -Append
  }
}

$vsNinja = Join-Path $vsPath 'Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja'
if (-not (Get-Command ninja -ErrorAction SilentlyContinue) -and (Test-Path (Join-Path $vsNinja 'ninja.exe'))) {
  $vsNinja | Out-File -FilePath $env:GITHUB_PATH -Encoding utf8 -Append
}

if (-not $NoOpenSSL) {
  function Find-OpenSSL {
    $candidates = @()
    if ($env:OPENSSL_ROOT_DIR) { $candidates += $env:OPENSSL_ROOT_DIR }
    $candidates += @(
      'C:\Program Files\OpenSSL',
      'C:\Program Files\OpenSSL-Win64',
      'C:\vcpkg\installed\x64-windows'
    )
    $candidates += @(Get-ChildItem -Path 'C:\Program Files' -Directory -Filter 'OpenSSL*' -ErrorAction SilentlyContinue | ForEach-Object { $_.FullName })
    foreach ($dir in ($candidates | Select-Object -Unique)) {
      if (-not $dir -or -not (Test-Path (Join-Path $dir 'include\openssl\ssl.h'))) { continue }
      $libDir = Join-Path $dir 'lib'
      if ((Test-Path $libDir) -and (Get-ChildItem -Path $libDir -Recurse -Filter '*ssl*.lib' -ErrorAction SilentlyContinue | Select-Object -First 1)) {
        return $dir
      }
    }
    return $null
  }

  $openssl = Find-OpenSSL
  if (-not $openssl) {
    choco install openssl --version=4.1.1 -y --no-progress
    if ($LASTEXITCODE -ne 0) { throw "choco install openssl failed ($LASTEXITCODE)" }
    $openssl = Find-OpenSSL
  }
  if (-not $openssl) { throw 'OpenSSL headers and MSVC import libraries not found' }
  "OPENSSL_ROOT_DIR=$openssl" | Out-File -FilePath $env:GITHUB_ENV -Encoding utf8 -Append
  $opensslBin = Join-Path $openssl 'bin'
  if (Test-Path $opensslBin) {
    $opensslBin | Out-File -FilePath $env:GITHUB_PATH -Encoding utf8 -Append
  }
  Write-Host "OpenSSL: $openssl"
}
Write-Host "VS: $vsPath"

if ($Cuda) {
  $ErrorActionPreference = 'Stop'
  # redistrib_13.5.0.json of NVIDIA, windows-x86_64 entries; the toolkit EULA applies (docs/contribute/licenses.md)
  $parts = @(
    @{ path = 'cuda_nvcc/windows-x86_64/cuda_nvcc-windows-x86_64-13.5.37-archive.zip'; sha = 'daf9ea2304917ea6426be5fbe0e86c34cccc07c4f593cbc9070da54a8f7f4b27' },
    @{ path = 'libnvvm/windows-x86_64/libnvvm-windows-x86_64-13.5.37-archive.zip'; sha = '0cb16fa041acd156b3654b66f182f65373a4ebfd4c2353ce7303f4d1b1eb88b2' },
    @{ path = 'cuda_cudart/windows-x86_64/cuda_cudart-windows-x86_64-13.5.37-archive.zip'; sha = 'ef9747b13bd2c2c199a5f2756b56c94d0b5acf04556ce95ef4649122ee9b752a' },
    @{ path = 'cccl/windows-x86_64/cccl-windows-x86_64-13.3.5.0.6-archive.zip'; sha = '33b31a28db58aff9bd0a60a53e8424086b65da0684dade8f3c81ff2ff6f6a563' },
    @{ path = 'cuda_crt/windows-x86_64/cuda_crt-windows-x86_64-13.5.37-archive.zip'; sha = 'acf9730a9731f08fab5719684ed3e64f16cb592571c700bfa342fe32d3ca2047' },
    @{ path = 'cuda_profiler_api/windows-x86_64/cuda_profiler_api-windows-x86_64-13.5.25-archive.zip'; sha = 'af57c44ed06758ae8767dd6a0ff4ceaa85da2a037894981a59c1a9a18e81dfe6' }
  )
  $root = Join-Path $env:RUNNER_TEMP 'cuda-13.5.0'
  $dl = Join-Path $env:RUNNER_TEMP 'cuda-dl'
  New-Item -ItemType Directory -Force -Path $root, $dl | Out-Null
  foreach ($p in $parts) {
    $zip = Join-Path $dl (Split-Path $p.path -Leaf)
    Invoke-WebRequest -Uri "$env:CUDA_REDIST/$($p.path)" -OutFile $zip -UseBasicParsing
    $got = (Get-FileHash -Algorithm SHA256 -Path $zip).Hash
    if ($got -ine $p.sha) { throw "sha256 mismatch for $($p.path): $got" }
    $dir = Join-Path $dl ([IO.Path]::GetFileNameWithoutExtension($zip))
    Expand-Archive -Path $zip -DestinationPath $dir -Force
    $top = Get-ChildItem -Path $dir -Directory | Select-Object -First 1
    Copy-Item -Path (Join-Path $top.FullName '*') -Destination $root -Recurse -Force
  }
  "CUDA_PATH=$root" | Out-File -FilePath $env:GITHUB_ENV -Encoding utf8 -Append
  "CUDAToolkit_ROOT=$root" | Out-File -FilePath $env:GITHUB_ENV -Encoding utf8 -Append
  (Join-Path $root 'bin') | Out-File -FilePath $env:GITHUB_PATH -Encoding utf8 -Append
  Get-ChildItem $root | Format-Table Name -AutoSize
  & (Join-Path $root 'bin\nvcc.exe') --version
}

if ($Hip) {
  $ErrorActionPreference = 'Stop'
  # Official AMD ROCm 7.2.1 Windows core wheel (includes Clang 22 HIP compiler, headers, bitcode, amdhip64.lib).
  # Build-only SDK (not shipped); end users rely on amdhip64_7.dll from the AMD Radeon Windows display driver.
  $whlUrl = 'https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm_sdk_core-7.2.1-py3-none-win_amd64.whl'
  $whlSha = 'f68989d48df71cbfc3cb68bf705dc37c0f56e9666feddb59a1a0f5ff7539fe1c'
  $root = Join-Path $env:RUNNER_TEMP 'rocm-7.2.1'
  $dl = Join-Path $env:RUNNER_TEMP 'rocm-dl'
  New-Item -ItemType Directory -Force -Path $root, $dl | Out-Null
  $whl = Join-Path $dl 'rocm_sdk_core-7.2.1-py3-none-win_amd64.whl'
  & curl.exe -fsSL --retry 3 --connect-timeout 30 --max-time 600 -o $whl $whlUrl
  if ($LASTEXITCODE -ne 0) { throw "curl failed downloading $whlUrl ($LASTEXITCODE)" }
  $got = (Get-FileHash -Algorithm SHA256 -Path $whl).Hash
  if ($got -ine $whlSha) { throw "sha256 mismatch for rocm_sdk_core-7.2.1: $got" }
  & tar.exe -xf $whl -C $root
  if ($LASTEXITCODE -ne 0) { throw "tar failed extracting $whl ($LASTEXITCODE)" }
  $rocmPath = Join-Path $root '_rocm_sdk_core'
  # CMake 4 (enable_language(HIP)) needs lib/cmake/hip-lang, which only the devel wheel carries, as a tarball that
  # TheRock's `rocm-sdk init` unpacks into the core directory. Only lib/cmake is taken: the rest of the tarball is
  # symlinks that point back into the core package (extracting them over the real files breaks amdclang++.exe) plus
  # libraries and headers that the build does not use.
  $devUrl = 'https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm_sdk_devel-7.2.1-py3-none-win_amd64.whl'
  $devSha = '19e6ee67e13432b7c1e8a4077df795dcb1239546ae314700c4b4d97e5b4b8f63'
  $devWhl = Join-Path $dl 'rocm_sdk_devel-7.2.1-py3-none-win_amd64.whl'
  & curl.exe -fsSL --retry 3 --connect-timeout 30 --max-time 600 -o $devWhl $devUrl
  if ($LASTEXITCODE -ne 0) { throw "curl failed downloading $devUrl ($LASTEXITCODE)" }
  $got = (Get-FileHash -Algorithm SHA256 -Path $devWhl).Hash
  if ($got -ine $devSha) { throw "sha256 mismatch for rocm_sdk_devel-7.2.1: $got" }
  $devDir = Join-Path $dl 'devel'
  New-Item -ItemType Directory -Force -Path $devDir | Out-Null
  & tar.exe -xf $devWhl -C $devDir rocm_sdk_devel/_devel.tar
  if ($LASTEXITCODE -ne 0) { throw "tar failed extracting $devWhl ($LASTEXITCODE)" }
  & tar.exe -xf (Join-Path $devDir 'rocm_sdk_devel\_devel.tar') -C $rocmPath --strip-components=1 _rocm_sdk_devel/lib/cmake
  if ($LASTEXITCODE -ne 0) { throw "tar failed unpacking the devel tarball ($LASTEXITCODE)" }
  Remove-Item -Recurse -Force $devDir, $devWhl
  if (-not (Test-Path (Join-Path $rocmPath 'lib\cmake\hip-lang\hip-lang-config.cmake'))) { throw 'hip-lang-config.cmake missing after the devel unpack' }
  $hipCxx = Join-Path $rocmPath 'lib\llvm\bin\amdclang++.exe'
  if (-not (Test-Path $hipCxx)) { throw "amdclang++.exe not found at $hipCxx" }
  "ROCM_PATH=$rocmPath" | Out-File -FilePath $env:GITHUB_ENV -Encoding utf8 -Append
  "TONA_HIPCXX=$hipCxx" | Out-File -FilePath $env:GITHUB_ENV -Encoding utf8 -Append
  (Join-Path $rocmPath 'bin') | Out-File -FilePath $env:GITHUB_PATH -Encoding utf8 -Append
  (Join-Path $rocmPath 'lib\llvm\bin') | Out-File -FilePath $env:GITHUB_PATH -Encoding utf8 -Append
  & $hipCxx --version
}
