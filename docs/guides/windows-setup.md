# Preparar la estación de investigación

El equipo del protocolo es un Windows x64 con una GeForce RTX 2080 Ti de 11 GB, un Intel Core i9-10850K y 16 GB de RAM. Usa una GPU a la vez. Reserva espacio en un SSD para el entorno CUDA, los datos, las cachés de pesos y los mapas por imagen. Como presupuesto inicial, deja unos 30 GB libres más el tamaño de los conjuntos de datos y de las salidas. Comprueba el espacio tras la primera corrida.

## Instalación en PowerShell

Instala Git y uv. Si ya están disponibles, empieza por clonar. Usa un controlador NVIDIA que admita CUDA 12.4 o posterior y comprueba que `nvidia-smi` identifica la tarjeta. La distribución CUDA seleccionada está en el archivo de dependencias. [Instalación de uv](https://docs.astral.sh/uv/getting-started/installation/) · [Versiones de PyTorch para CUDA 12.4](https://pytorch.org/get-started/previous-versions/)

```powershell
winget install --id Git.Git -e
winget install --id astral-sh.uv -e
```

Abre otra consola después de la instalación. Clona la revisión que contenga los cuadernos en una ruta corta. Desde la raíz, ejecuta lo siguiente.

```powershell
git clone https://github.com/waldaara/materia-integradora.git
cd materia-integradora
nvidia-smi
uv python install 3.11
uv sync --locked
Copy-Item .env.example .env
notepad .env
uv run --locked jupyter lab
```

Usa el enlace local que imprime Jupyter. Abre `notebooks/00-environment.ipynb` y ejecuta todas las celdas con el kernel del proyecto. La prueba verifica el intérprete, CUDA, una multiplicación FP16 y tres métricas de ejemplo. Si falla, comprueba primero la ruta de Python y la versión del controlador. Reanuda desde esta prueba después de corregirlos.

El archivo `uv.lock` fija las dependencias para Windows x64 y Python 3.11, entre ellas PyTorch 2.6.0+cu124, Torchvision 0.21.0+cu124 y Anomalib 2.6.2. Las ruedas CUDA proceden del índice explícito de PyTorch. Las primeras ejecuciones pueden requerir Internet para los pesos, Imagenette y las texturas DTD. [Integración oficial de uv con PyTorch](https://docs.astral.sh/uv/guides/integration/pytorch/) · [Distribución de Anomalib](https://pypi.org/project/anomalib/2.6.2/)

## Reproducir una corrida

Conserva la revisión de Git, el lockfile, los JSON de configuración y la carpeta de resultados. El registro guarda versiones de Python, paquetes, CUDA y controlador, GPU, semilla, huellas de datos y configuración, tiempos y memoria. Después del preflight de los cuatro modelos, archiva el entorno aceptado con esas evidencias. El estudio de diciembre de 2026 usó Python 3.11.18, PyTorch 2.6.0+cu124, Anomalib 2.6.2, Lightning 2.6.6 y el controlador NVIDIA 610.88. El flujo suministrado es nativo de Windows. Una imagen Docker requeriría su propia validación de CUDA y del sistema operativo antes de usarla para reproducir resultados.

En otra sesión vuelve a la raíz del clon y ejecuta `uv run --locked jupyter lab`. Reinicia el kernel al cambiar de arquitectura o después de un error de memoria. Evita abrir dos entrenamientos en la misma GPU.

## Ejecutar por SSH sin Jupyter

Por SSH no hay escritorio: `notepad` y las ventanas de `matplotlib` se quedan colgados. Escribe el `.env` desde la consola, sin BOM:

```powershell
[IO.File]::WriteAllText("$PWD\.env", "ROBOFLOW_API_KEY=...`nROBOFLOW_WORKSPACE=...`nROBOFLOW_PROJECT=...`nROBOFLOW_VERSION=...`n")
```

El `tar` de Windows no abre `.tar.xz`. Descomprime MVTec AD con el Python del proyecto:

```powershell
uv run --locked python -c "import tarfile; tarfile.open('bottle.tar.xz').extractall('data/benchmarks/mvtec-ad')"
```

IPython ejecuta un cuaderno completo desde la terminal: `uv run --locked ipython notebooks\00-environment.ipynb`. Un proceso lanzado directamente desde la sesión SSH muere al cortarse la conexión. Si lo creas con WMI, queda fuera de la sesión y sigue corriendo. La salida va a un log:

```powershell
$repo = (Get-Location).Path
$uv = (Get-Command uv).Source
$nb = "notebooks\models\patchcore\run.ipynb"
$log = "$repo\artifacts\logs\patchcore.log"
New-Item -ItemType Directory -Force "$repo\artifacts\logs" | Out-Null
$cmd = "cmd /c set PYTHONUNBUFFERED=1&& set PYTHONUTF8=1&& set MPLBACKEND=Agg&& `"$uv`" run --locked ipython `"$nb`" > `"$log`" 2>&1"
Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine=$cmd; CurrentDirectory=$repo}
Get-Content $log -Wait -Tail 20 -Encoding UTF8
```

`Ctrl+C` solo deja de mostrar el log. `Get-Process python` indica si el proceso sigue vivo. Define `$repo` y `$uv` en cada consola nueva: si quedan vacíos, el proceso termina al instante sin crear el log.

Los cuadernos de modelos leen `RUN_STAGE` y `RUN_SEED`. Dentro de `$cmd`, antes de invocar uv, puedes insertar `set RUN_STAGE=baseline&& set RUN_SEED=17&&`. Define las variables dentro del proceso creado por WMI. Consulta los [comandos para la estación con E1 y E8 completos](experiments.md#continuar-en-la-estación-windows). Para encadenar corridas une los comandos con `&&` en un solo `cmd /c`, para que corran una detrás de otra. Desactiva la suspensión de la estación (`powercfg /change standby-timeout-ac 0`) antes de entrenamientos largos.
