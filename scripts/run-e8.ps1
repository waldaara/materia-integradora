# Entrena E8 en orden: preflight, benchmark (solo SuperSimpleNet sin supervisión) y baseline con las tres semillas.
# Uso desde la raíz del clon: powershell -ExecutionPolicy Bypass -File scripts\run-e8.ps1 [-Models unet,segformer]
# Cada corrida es un proceso nuevo, como un kernel nuevo. Si una etapa falla, se salta el resto de ese modelo.
# Las etapas que ya figuran como PASS en progress.log no se repiten, así que se puede relanzar tras un reinicio.
param([string[]]$Models = @("unet", "deeplabv3plus", "segformer", "upernet", "supersimplenet-sup", "supersimplenet"))
$ErrorActionPreference = "Continue"
$env:PYTHONUNBUFFERED = "1"; $env:PYTHONUTF8 = "1"; $env:MPLBACKEND = "Agg"
$logs = "artifacts\logs\e8"
New-Item -ItemType Directory -Force $logs | Out-Null
foreach ($model in $Models) {
    $config = Get-Content "configs\models\$model.json" | ConvertFrom-Json
    $stages = @(, @("preflight", $config.seeds[0]))
    if ($model -eq "supersimplenet") { $stages += , @("benchmark", $config.seeds[0]) }
    foreach ($seed in $config.seeds) { $stages += , @("baseline", $seed) }
    foreach ($item in $stages) {
        $done = "PASS $model $($item[0]) $($item[1])"
        if ((Test-Path "$logs\progress.log") -and (Select-String -Path "$logs\progress.log" -Pattern "$done$" -Quiet)) { continue }
        $env:RUN_STAGE = $item[0]; $env:RUN_SEED = "$($item[1])"
        $log = "$logs\$model-$($item[0])-$($item[1]).log"
        "$(Get-Date -Format s) INICIO $model $($item[0]) $($item[1])" | Add-Content "$logs\progress.log"
        uv run --locked ipython "notebooks\models\$model\run.ipynb" *> $log
        # IPython puede salir con 0 aunque falle una celda: también se busca la traza en el log.
        $failed = $LASTEXITCODE -ne 0 -or (Select-String -Path $log -Pattern "Traceback" -Quiet)
        $status = if ($failed) { "FAIL" } else { "PASS" }
        "$(Get-Date -Format s) $status $model $($item[0]) $($item[1])" | Add-Content "$logs\progress.log"
        if ($status -eq "FAIL") { break }
    }
}
"$(Get-Date -Format s) FIN" | Add-Content "$logs\progress.log"
