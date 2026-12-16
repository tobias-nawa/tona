# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Downloads Tona for Windows (x86-64) into a temporary folder, verifies the SHA-256 checksum and Authenticode
# signature, runs the guided setup (`tona.exe setup`), and removes the temporary folder on exit. All setup logic lives
# in the Authenticode-signed `tona.exe` binary.
$ErrorActionPreference = 'Stop'

if (-not [Environment]::Is64BitOperatingSystem -or ($env:PROCESSOR_ARCHITECTURE -ne 'AMD64' -and $env:PROCESSOR_ARCHITEW6432 -ne 'AMD64')) {
    throw 'tona: Windows x86-64 is required. See https://github.com/tobias-nawa/tona/blob/main/docs/install.md'
}

[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

$repo = if ($env:TONA_RELEASE_REPO) { $env:TONA_RELEASE_REPO } else { 'tobias-nawa/tona' }
if ($repo -cnotmatch '\A[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+\z' -or $repo -match '(\A\.\.?/|/\.\.?\z)') {
    throw "tona: invalid TONA_RELEASE_REPO: $repo"
}

$version = if ($env:TONA_VERSION) { $env:TONA_VERSION } else { 'latest' }
if ($version -cnotmatch '\A(latest|v[0-9]+\.[0-9]+\.[0-9]+([.-][A-Za-z0-9]+)*)\z') {
    throw "tona: invalid TONA_VERSION: $version"
}

$asset = 'windows-x86_64-tona.exe'
if ($version -eq 'latest') {
    $baseUrl = "https://github.com/$repo/releases/latest/download"
} else {
    $baseUrl = "https://github.com/$repo/releases/download/$version"
}
$url = "$baseUrl/$asset"
$sumsUrl = "$baseUrl/SHA256SUMS"

$tmp = Join-Path $env:TEMP ('tona-install.' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $tmp | Out-Null
$rc = 0
$prevProgress = $ProgressPreference
$ProgressPreference = 'SilentlyContinue'
try {
    $sums = Join-Path $tmp 'SHA256SUMS'
    $bin = Join-Path $tmp 'tona.exe'
    Invoke-WebRequest -Uri $sumsUrl -OutFile $sums -UseBasicParsing
    Invoke-WebRequest -Uri $url -OutFile $bin -UseBasicParsing

    $expected = $null
    foreach ($line in Get-Content -LiteralPath $sums) {
        if ($line -match '\A([0-9a-fA-F]{64})\s+(\S+)\z' -and $Matches[2] -eq $asset) {
            $expected = $Matches[1].ToLowerInvariant()
            break
        }
    }
    if (-not $expected) {
        throw "tona: $asset not found in SHA256SUMS"
    }
    $actual = (Get-FileHash -Algorithm SHA256 -LiteralPath $bin).Hash.ToLowerInvariant()
    if ($actual -ne $expected) {
        throw "tona: SHA-256 mismatch for $asset (expected $expected, got $actual)"
    }

    $sig = Get-AuthenticodeSignature -LiteralPath $bin
    if ($sig.Status -ne 'Valid') {
        throw "tona: Authenticode signature verification failed for ${asset}: $($sig.Status) ($($sig.StatusMessage))"
    }
    if ($repo -eq 'tobias-nawa/tona') {
        $rdns = @($sig.SignerCertificate.SubjectName.Format($true) -split '\r?\n' | ForEach-Object { $_.Trim() })
        $simpleName = $sig.SignerCertificate.GetNameInfo([System.Security.Cryptography.X509Certificates.X509NameType]::SimpleName, $false)
        if (($rdns -cnotcontains 'CN=Tobias Nawa') -or ($simpleName -cne 'Tobias Nawa')) {
            throw "tona: unexpected signer subject on ${asset}: $($sig.SignerCertificate.Subject)"
        }
    }

    $setupArgs = @($args)
    if ($setupArgs.Length -gt 0 -and $setupArgs[0] -eq 'setup') {
        $setupArgs = @($setupArgs | Select-Object -Skip 1)
    }
    & $bin setup @setupArgs
    $rc = if ($null -ne $LASTEXITCODE) { $LASTEXITCODE } else { 0 }
} finally {
    $ProgressPreference = $prevProgress
    Remove-Item -Recurse -Force -LiteralPath $tmp -ErrorAction SilentlyContinue
}
if ($rc -ne 0) {
    if ($PSCommandPath) { exit $rc }
    throw "tona: setup exited with code $rc"
}
