# Ejecuta en serie una lista de corridas de E2, E4, E5 o E9. Por defecto usa notebooks/evaluation/03-ablations.ipynb.
# Uso desde la raíz del clon: powershell -ExecutionPolicy Bypass -File scripts\run-queue.ps1 -Queue <archivo>
# Cada línea del archivo es una corrida, con sus variables separadas por espacios:
#   MODEL=dinomaly NORMAL_FRACTION=0.25 RUN_SEED=17
#   VARIANT=unet-r512 RUN_SEED=17
#   NOTEBOOK=08-variants ACTION=test STUDY=scarcity
#   NOTEBOOK=synthetic-study SYNTHETIC_ACTION=train SYNTHETIC_VARIANT=unet-project RUN_SEED=17
# El archivo se vuelve a leer antes de cada corrida, así que se pueden añadir líneas sobre la marcha.
# Las corridas que ya figuran como PASS o FAIL en progress.log no se repiten.
param([Parameter(Mandatory)][string]$Queue)
$ErrorActionPreference = "Continue"
$env:PYTHONUNBUFFERED = "1"; $env:PYTHONUTF8 = "1"; $env:MPLBACKEND = "Agg"
$logs = "artifacts\logs\queue"
New-Item -ItemType Directory -Force $logs | Out-Null
$lane = [IO.Path]::GetFileNameWithoutExtension($Queue)
$progress = "$logs\$lane-progress.log"
while ($true) {
    $done = if (Test-Path $progress) { Get-Content $progress | ForEach-Object { ($_ -split " ", 3)[2] } } else { @() }
    $job = Get-Content $Queue | ForEach-Object { $_.Trim() } | Where-Object { $_ -and $_ -notin $done } | Select-Object -First 1
    if (-not $job) { break }
    foreach ($name in "NOTEBOOK", "MODEL", "NORMAL_FRACTION", "HORIZONTAL_FLIP", "VARIANT", "RUN_SEED", "ACTION", "STUDY", "VARIANTS", "SYNTHETIC_ACTION", "SYNTHETIC_VARIANT", "SELECTED_RUNS") { Remove-Item "Env:$name" -ErrorAction SilentlyContinue }
    foreach ($pair in $job -split " ") { $key, $value = $pair -split "=", 2; Set-Item "Env:$key" $value }
    $log = "$logs\$($job -replace '[^A-Za-z0-9.=-]', '_').log"
    $notebook = if ($env:NOTEBOOK) { $env:NOTEBOOK } else { "03-ablations" }
    $path = if ($notebook -eq "synthetic-study") { "notebooks\models\draem-ref" } else { "notebooks\evaluation" }
    uv run --locked ipython "$path\$notebook.ipynb" *> $log
    # IPython puede salir con 0 aunque falle una celda: también se busca la traza en el log.
    $failed = $LASTEXITCODE -ne 0 -or (Select-String -Path $log -Pattern "Traceback" -Quiet)
    "$(Get-Date -Format s) $(if ($failed) { 'FAIL' } else { 'PASS' }) $job" | Add-Content $progress
}
