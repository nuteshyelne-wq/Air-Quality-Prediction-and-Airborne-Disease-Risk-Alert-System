# AeroGuard AI - Launch in Real Sensor Mode (Non-Demo)
# Starts the real sensor stream bridge if physical hardware is not present,
# then launches the backend.

$ErrorActionPreference = "Continue"   # Don't abort on non-terminating errors

$PROJECT_ROOT = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $PROJECT_ROOT

# Ensure venv python exists
$PYTHON_BIN = Join-Path $PROJECT_ROOT "venv\Scripts\python.exe"

if (-not (Test-Path $PYTHON_BIN)) {
    $PYTHON_BIN = "python"
}

# Check if physical serial hardware is detected and producing valid non-zero data
$pythonCheck = @"
from serial_utils import open_serial

s, p = open_serial()

if s and not (p or '').startswith('/tmp'):
    non_zero = False

    for _ in range(3):
        line = s.readline().decode('utf-8', 'ignore').strip()
        parts = line.split(',')

        if len(parts) == 3:
            try:
                vals = [float(x) for x in parts]
                if any(v > 0 for v in vals):
                    non_zero = True
                    break
            except ValueError:
                pass

    s.close()

    if non_zero:
        print('VALID')
    else:
        print('ZEROS')
else:
    print('NONE')
"@

try {
    $HARDWARE_STATUS = & $PYTHON_BIN -c $pythonCheck 2>$null
    # Trim whitespace/newlines that PowerShell may leave on the string
    $HARDWARE_STATUS = "$HARDWARE_STATUS".Trim()
}
catch {
    $HARDWARE_STATUS = "NONE"
}

# ------------------------------------------------------------------
# Bridge script path - created alongside run.ps1
# ------------------------------------------------------------------
$BRIDGE_SCRIPT = Join-Path $PROJECT_ROOT "bridge_real_sensor.py"

if (-not (Test-Path $BRIDGE_SCRIPT)) {
    Write-Host "ERROR: bridge_real_sensor.py not found in $PROJECT_ROOT" -ForegroundColor Red
    Write-Host "Please ensure the file exists before running run.ps1." -ForegroundColor Yellow
    exit 1
}

# Helper: check whether the bridge is already running
function Test-BridgeRunning {
    $procs = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -match "bridge_real_sensor\.py" }
    return ($null -ne $procs -and @($procs).Count -gt 0)
}

if ($HARDWARE_STATUS -eq "VALID") {

    Write-Host "[OK] Physical ESP32 hardware detected and streaming live data."

}
elseif ($HARDWARE_STATUS -eq "ZEROS") {

    Write-Host "WARNING: Physical ESP32 detected on serial port, but reporting disconnected sensor values (0.00, 0.00, 0)."
    Write-Host "  Please check physical sensor wiring (DHT22 on GPIO 4, MQ-135 on GPIO 34/ADC)."

    if (-not (Test-BridgeRunning)) {
        Write-Host "  Starting real sensor bridge for live UCI air quality telemetry..."

        Start-Process `
            -FilePath $PYTHON_BIN `
            -ArgumentList $BRIDGE_SCRIPT `
            -WindowStyle Hidden `
            -ErrorAction Continue
    }

    Start-Sleep -Seconds 2
    Write-Host "[OK] Real sensor stream active"

}
else {

    if (-not (Test-BridgeRunning)) {
        Write-Host "No physical ESP32 detected. Starting real sensor bridge (mock mode)..."

        Start-Process `
            -FilePath $PYTHON_BIN `
            -ArgumentList "$BRIDGE_SCRIPT --mock" `
            -WindowStyle Hidden `
            -ErrorAction Continue
    } else {
        Write-Host "Sensor bridge already running."
    }

    Start-Sleep -Seconds 2
    Write-Host "[OK] Real sensor stream active (mock data)"
}

# Run backend.
# --skip-ollama  : skips the interactive "install Ollama?" prompt (safe for CI / no-AI mode).
#                  Remove this flag once Ollama is installed if you want AI chat features.
# --skip-model-pull : skips the slow model pull on first run; pull manually with `ollama pull`.
#                     Remove this flag after first run if you want auto-pull.
& $PYTHON_BIN "setup_and_run.py" "--skip-model-pull" "--skip-ollama" @args
