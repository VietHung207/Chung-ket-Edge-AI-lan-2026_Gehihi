param(
    [string]$Port = ""
)
$ErrorActionPreference = "Stop"

# 1. Tim file binary gop duy nhat (hoat dong tren moi o dia C:, D:, USB, Desktop...)
$Cand1 = Join-Path $PSScriptRoot "binaries\gehihi_edge_ai_2026_merged.bin"
$Cand2 = Join-Path $PSScriptRoot "Gehihi_ChungKet_Submission\binaries\gehihi_edge_ai_2026_merged.bin"
$Cand3 = Join-Path $PSScriptRoot "edge-ai-challenge-2026-final\dist\gehihi_edge_ai_2026_merged.bin"
$Bin = if (Test-Path -LiteralPath $Cand1) { $Cand1 } elseif (Test-Path -LiteralPath $Cand2) { $Cand2 } else { $Cand3 }

if (!(Test-Path -LiteralPath $Bin)) {
    throw "Khong tim thay file binary: $Bin"
}

# 2. Tu dong tim cong COM neu khong truyen -Port
$PortArgs = @()
if (![string]::IsNullOrWhiteSpace($Port)) {
    $PortArgs = @("-p", $Port)
    Write-Host "==> Su dung cong chi dinh: $Port" -ForegroundColor Yellow
} else {
    $Ports = [System.IO.Ports.SerialPort]::GetPortNames() | Sort-Object
    Write-Host "==> Tu dong quet cong USB tim ESP32-S3 ($($Ports -join ', '))..." -ForegroundColor Cyan
}

$FlashTail = @("--chip", "esp32s3") + $PortArgs + @("-b", "460800", "--before=default_reset", "--after=hard_reset", "write_flash", "0x0", "$Bin")

# 3. Tu dong tim esptool tren MOI may tinh cua BTC (ESP-IDF CMD, C:\Espressif, VSCode .espressif, D:\Espressif, global PATH)
$PyExe = $null
$EsptoolPy = $null

if ($env:IDF_PYTHON_ENV_PATH -and $env:IDF_PATH) {
    $p = Join-Path $env:IDF_PYTHON_ENV_PATH "Scripts\python.exe"
    $e = Join-Path $env:IDF_PATH "components\esptool_py\esptool\esptool.py"
    if ((Test-Path -LiteralPath $p) -and (Test-Path -LiteralPath $e)) { $PyExe = $p; $EsptoolPy = $e }
}

if (!$PyExe) {
    $pyCands = @()
    foreach ($root in @("C:\Espressif", "D:\Espressif", "$env:USERPROFILE\.espressif", "C:\esp", "D:\esp")) {
        if (Test-Path -LiteralPath $root) {
            $pyCands += Get-ChildItem -Path $root -Recurse -Filter "python.exe" -ErrorAction SilentlyContinue | Where-Object { $_.FullName -match "venv|python_env" }
        }
    }
    $esptoolCands = @()
    foreach ($root in @("C:\Espressif", "D:\Espressif", "$env:USERPROFILE\esp", "$env:USERPROFILE\.espressif", "C:\esp", "D:\esp")) {
        if (Test-Path -LiteralPath $root) {
            $esptoolCands += Get-ChildItem -Path $root -Recurse -Filter "esptool.py" -ErrorAction SilentlyContinue
        }
    }
    if ($pyCands.Count -gt 0 -and $esptoolCands.Count -gt 0) {
        $PyExe = ($pyCands | Sort-Object FullName -Descending | Select-Object -First 1).FullName
        $EsptoolPy = ($esptoolCands | Sort-Object FullName -Descending | Select-Object -First 1).FullName
    }
}

Write-Host "==> Dang nap $Bin vao dia chi 0x0..." -ForegroundColor Cyan
if ($PyExe -and $EsptoolPy) {
    & $PyExe $EsptoolPy @FlashTail
} elseif (Get-Command "esptool.py" -ErrorAction SilentlyContinue) {
    esptool.py @FlashTail
} elseif (Get-Command "esptool" -ErrorAction SilentlyContinue) {
    esptool @FlashTail
} else {
    python -m esptool @FlashTail
}

if ($LASTEXITCODE -ne 0) {
    throw "Nap firmware that bai! Hay giu nut BOOT -> bam RST -> tha BOOT roi chay lai."
}
Write-Host ""
Write-Host "==================================================================" -ForegroundColor Green
Write-Host " NAP THANH CONG! Ket noi Wi-Fi: GEHIHI-EDGE (Pass: Gehihi2026!)" -ForegroundColor Green
Write-Host " Sau do mo trinh duyet truy cap: http://192.168.4.1/" -ForegroundColor Green
Write-Host "==================================================================" -ForegroundColor Green
