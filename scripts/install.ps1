# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Downloads Tona for Windows (x86-64) into a temporary folder, runs the guided setup (`tona.exe`), and removes the
# temporary folder on exit. All setup logic lives in the Authenticode-signed `tona.exe` binary.
$ErrorActionPreference = 'Stop'

if (-not [Environment]::Is64BitOperatingSystem -or $env:PROCESSOR_ARCHITECTURE -ne 'AMD64') {
    throw 'tona: Windows x86-64 is required. See https://github.com/tobias-nawa/tona/blob/main/docs/install.md'
}

[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

$repo = if ($env:TONA_RELEASE_REPO) { $env:TONA_RELEASE_REPO } else { 'tobias-nawa/tona' }
$asset = 'windows-x86_64-tona.exe'
if ($env:TONA_VERSION) {
    $url = "https://github.com/$repo/releases/download/$($env:TONA_VERSION)/$asset"
} else {
    $url = "https://github.com/$repo/releases/latest/download/$asset"
}

$tmp = Join-Path $env:TEMP ('tona-install.' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $tmp | Out-Null
try {
    $bin = Join-Path $tmp 'tona.exe'
    Invoke-WebRequest -Uri $url -OutFile $bin
    & $bin @args
} finally {
    Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
}
