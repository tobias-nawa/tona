# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Shows side by side what each source says about the video memory of the adapters of this Windows PC:
#   total   DXGI dedicated size (what `tona setup` reports as the card)
#   counter "GPU Adapter Memory\Dedicated Usage" per adapter (all processes; the figure Task Manager shows)
#   hip     hipMemGetInfo of the HIP runtime: free and total of device 0 (this process's view)
#   setup   the GPU line of `tona detect` (VRAM in use, or "not known") and the VRAM `tona setup` plans with
# Run it once with the PC idle and once with a game or browser holding VRAM; the counter and the setup number must
# grow with the other program, hip free may not. Usage: powershell -ExecutionPolicy Bypass -File win_vram_probe.ps1 [path\to\tona.exe]
param([string]$Tona = "tona.exe")
$ErrorActionPreference = "Continue"
function Gb($b) { if ($null -eq $b) { return "not known" } return ("{0:N2} GB" -f ($b / 1e9)) }

Write-Host "== counters (English path, works on any language of Windows)"
$counter = @{}
try {
    $set = (typeperf "\GPU Adapter Memory(*)\Dedicated Usage" -sc 1 2>$null | Where-Object { $_ -match '^"' }) -join "`n" | ConvertFrom-Csv
    foreach ($p in $set[0].PSObject.Properties) {
        if ($p.Name -match 'GPU Adapter Memory\((?<i>[^)]+)\)') { $counter[$Matches.i] = [double]$p.Value }
    }
} catch { Write-Host "counter not readable: $_" }
if ($counter.Count -eq 0) { Write-Host "no GPU Adapter Memory instance found: the engine and the setup report the usage as not known" }
$counter.GetEnumerator() | ForEach-Object { Write-Host ("{0,-40} {1}" -f $_.Key, (Gb $_.Value)) }

Write-Host "== DXGI total (dedicated, per adapter, from the registry of the display class)"
Get-ChildItem "HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11cf-bfc1-08002be10318}" -ErrorAction SilentlyContinue |
    ForEach-Object {
        $v = Get-ItemProperty $_.PSPath -ErrorAction SilentlyContinue
        if ($v.DriverDesc -and $v.'HardwareInformation.qwMemorySize') { Write-Host ("{0,-40} {1}" -f $v.DriverDesc, (Gb ([double]$v.'HardwareInformation.qwMemorySize'))) }
    }

Write-Host "== hipMemGetInfo, device 0 (needs the HIP SDK or the AMD driver runtime)"
$dll = @("amdhip64_7.dll", "amdhip64_6.dll", "amdhip64.dll") | Where-Object { Test-Path (Join-Path $env:SystemRoot "System32\$_") } | Select-Object -First 1
if ($dll) {
    Add-Type -TypeDefinition @"
using System; using System.Runtime.InteropServices;
public static class HipProbe { [DllImport("$dll")] public static extern int hipMemGetInfo(out UIntPtr free, out UIntPtr total); }
"@
    $f = [UIntPtr]::Zero; $t = [UIntPtr]::Zero
    $rc = [HipProbe]::hipMemGetInfo([ref]$f, [ref]$t)
    Write-Host ("{0}: result {1}, free {2}, total {3}" -f $dll, $rc, (Gb $f.ToUInt64()), (Gb $t.ToUInt64()))
} else { Write-Host "no amdhip64 DLL in System32: skipped" }

Write-Host "== what the setup reports (the GPU line of the hardware text, and the VRAM it plans with = total - in use)"
& $Tona detect 2>$null | Select-String -Pattern '^GPU:' | ForEach-Object { Write-Host $_.Line }
$json = & $Tona setup --backend auto --dry-run --json --no-service 2>$null | Out-String
try {
    $plan = $json | ConvertFrom-Json
    Write-Host ("vram_planned_gb {0}, vram_limit_gb {1}" -f $plan.room.vram_planned_gb, $plan.room.vram_limit_gb)
} catch { Write-Host "plan is not JSON: $($json.Substring(0, [Math]::Min(300, $json.Length)))" }
