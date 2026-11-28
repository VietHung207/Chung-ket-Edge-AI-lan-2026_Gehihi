param(
    [string]$Port = "",
    [switch]$Flash,
    [switch]$Monitor,
    [switch]$Clean
)

$ErrorActionPreference = "Stop"
$SrcDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$BuildMirror = Join-Path $env:TEMP "fw_gehihi_final"

Write-Host "=== [1/4] Syncing firmware source to ASCII build directory ($BuildMirror) ===" -ForegroundColor Cyan
if (!(Test-Path $BuildMirror)) {
    New-Item -ItemType Directory -Path $BuildMirror -Force | Out-Null
}
$rc = (Start-Process -FilePath "robocopy.exe" -ArgumentList "`"$SrcDir`" `"$BuildMirror`" /MIR /XD build dist dist_lan_test binaries notebooks training_pipeline models .cache .git /XF sdkconfig sdkconfig.old /NFL /NDL /NJH /NJS" -Wait -PassThru).ExitCode
if ($rc -ge 8) { throw "Robocopy failed with exit code $rc" }

if ($Clean -and (Test-Path "$BuildMirror\build")) {
    Remove-Item -Recurse -Force "$BuildMirror\build"
    if (Test-Path "$BuildMirror\sdkconfig") { Remove-Item -Force "$BuildMirror\sdkconfig" }
}

Write-Host "=== [2/4] Activating ESP-IDF & Building Firmware ===" -ForegroundColor Cyan
if (!$env:IDF_PATH) {
    $prof = Get-ChildItem -Path "C:\Espressif\tools", "D:\Espressif\tools" -Filter "Microsoft.*.PowerShell_profile.ps1" -ErrorAction SilentlyContinue | Sort-Object Name -Descending | Select-Object -First 1
    if ($prof) { . $prof.FullName }
}
Push-Location $BuildMirror
try {
    idf.py build
    if ($LASTEXITCODE -ne 0) { throw "idf.py build failed!" }

    Write-Host "=== [3/4] Merging Single Factory Binary (gehihi_edge_ai_2026_merged.bin) ===" -ForegroundColor Cyan
    Push-Location "$BuildMirror\build"
    esptool.py --chip esp32s3 merge_bin -o "gehihi_edge_ai_2026_merged.bin" `@flash_args
    if ($LASTEXITCODE -ne 0) { throw "esptool merge_bin failed!" }
    Pop-Location

    Write-Host "=== [4/4] Copying Artifacts back to binaries/ ===" -ForegroundColor Cyan
    $DistDir = Join-Path $SrcDir "binaries"
    New-Item -ItemType Directory -Path $DistDir -Force | Out-Null
    Copy-Item "$BuildMirror\build\gehihi_edge_ai_2026_merged.bin" "$DistDir\" -Force
    Copy-Item "$BuildMirror\build\bootloader\bootloader.bin" "$DistDir\" -Force
    Copy-Item "$BuildMirror\build\partition_table\partition-table.bin" "$DistDir\" -Force
    Get-ChildItem "$BuildMirror\build\*.bin" | Copy-Item -Destination "$DistDir\" -Force

    if ($Flash) {
        $PortArgs = if ($Port) { @("-p", $Port) } else { @() }
        idf.py @PortArgs flash
    }
    if ($Monitor) {
        $PortArgs = if ($Port) { @("-p", $Port) } else { @() }
        idf.py @PortArgs monitor
    }
} finally {
    Pop-Location
}
