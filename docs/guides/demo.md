# Demo web de los cuatro modelos

La demo recibe una foto de una tapa y la pasa por PatchCore, EfficientAD-S, Dinomaly y DRAEM-Ref en paralelo. Para cada modelo muestra si la tapa es defectuosa, la puntuación frente al umbral y el mapa de anomalías superpuesto a la imagen. Sirve para presentar los modelos; no reemplaza la evaluación de los cuadernos ni reproduce sus métricas.

| Ruta | Contenido |
| --- | --- |
| `apps/api/` | API FastAPI que carga los pesos y ejecuta la inferencia |
| `apps/api/models.json` | Corrida elegida para cada modelo |
| `apps/web/` | Página estática (HTML, CSS y JS sin compilación) que sirve la misma API |
| `Dockerfile`, `compose.yaml` | Imagen de la demo y arranque con GPU |

## Qué modelos usa

`apps/api/models.json` fija una corrida de línea base por arquitectura. Por defecto es la semilla 17 de cada una, la primera de la configuración, elegida sin mirar TEST:

| Modelo | Corrida | Umbral (VAL) |
| --- | --- | ---: |
| PatchCore | `20261201T145039Z-67d86478` | 22,27 |
| EfficientAD-S | `20261201T160211Z-6a406e20` | 0,0617 |
| Dinomaly | `20261201T145236Z-64c03e87` | 0,0649 |
| DRAEM-Ref | `20261203T062139Z-1f93faa3` | 0,99987 |

Para usar otra semilla, cambia el identificador de corrida en ese archivo y reconstruye la imagen. La configuración y el umbral salen de `results/runs/<run-id>/`. Los pesos salen de `artifacts/runs/<run-id>/weights.pt` y la API comprueba su SHA-256 contra `weights_sha256` del registro antes de cargarlos.

## Cómo se interpreta la salida

- **Veredicto.** La tapa es defectuosa si `pred_score` alcanza el umbral de VAL que maximiza F1, igual que en la evaluación.
- **Mapa de calor.** El mapa del modelo normalizado entre su mínimo y su máximo en cada imagen. Muestra *dónde* mira más el modelo, no *cuánto*: incluso una tapa normal tiene zonas rojas. Se normaliza por imagen porque las escalas crudas varían mucho entre modelos, y el mapa de DRAEM-Ref está casi saturado cerca de 1 en toda la imagen.
- **Máscara.** Solo aparece si el veredicto es defectuosa. Marca el 2 % de píxeles más altos del mapa normalizado (`MASK_FRACTION`). Es una ayuda visual para la demo: el estudio no calibró un umbral por píxel y las métricas de localización de los cuadernos no usan esta máscara.
- **Encuadre.** La superposición se dibuja sobre la imagen que ve el modelo, con su redimensionado (256 px, o 448 px y recorte central de 392 px en Dinomaly).

## Ejecutar en la estación Windows con GPU

Hace falta Docker Desktop con el motor WSL 2. El controlador NVIDIA de la estación ya expone CUDA a WSL. Desde la raíz del clon, en PowerShell:

```powershell
git switch main
git pull
$runs = (Get-Content apps\api\models.json | ConvertFrom-Json).PSObject.Properties.Value
foreach ($r in $runs) { "{0}  {1}" -f $r, (Test-Path "artifacts\runs\$r\weights.pt") }
docker compose up --build
```

Las cuatro líneas deben mostrar `True`. La primera construcción descarga PyTorch con CUDA 12.4 y los backbones de PatchCore y Dinomaly, así que tarda varios minutos. Después abre <http://localhost:8000>. La línea de estado de la página indica el dispositivo (`cuda`) y si falta algún modelo. `compose.yaml` monta `artifacts\runs` como `/weights` en modo lectura; los pesos nunca entran en la imagen ni en Git.

Para abrirla desde otro equipo de la red, usa `http://<ip-de-la-estación>:8000` y permite el puerto 8000 en el firewall de Windows.

## Ejecutar en un equipo sin GPU (por ejemplo, el Mac)

La imagen también funciona con PyTorch para CPU, sin depender de la estación. Cada modelo tarda entre 0,2 y 0,9 s por imagen en un Mac con Apple Silicon. Docker no usa la GPU de Apple.

### 1. Copiar los pesos una sola vez

Solo se necesitan los cuatro `weights.pt` de `apps/api/models.json`, no todas las corridas. Van en la misma ruta que en la estación: `artifacts/runs/<run-id>/weights.pt`, dentro del clon. `artifacts/` está en `.gitignore`, así que nunca entran en Git. Desde la raíz del clon, cambia `<ip-de-la-estación>` y ejecuta:

```bash
for r in $(python3 -c "import json;print(' '.join(json.load(open('apps/api/models.json')).values()))"); do mkdir -p artifacts/runs/$r; scp -o 'User="materia integradora"' "<ip-de-la-estación>:materia-integradora/artifacts/runs/$r/weights.pt" artifacts/runs/$r/; done
```

Sin SSH, empaquétalos en la estación y cópialos como prefieras (USB, nube). Después extráelos en la raíz del clon con `tar -xf demo-weights.tar`:

```powershell
$runs = (Get-Content apps\api\models.json | ConvertFrom-Json).PSObject.Properties.Value
$files = $runs | ForEach-Object { "artifacts\runs\$_\weights.pt" }
tar -cf demo-weights.tar @files
```

### 2. Construir y arrancar

```bash
docker build --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu -t cap-anomaly-demo:cpu .
```

La imagen solo se construye una vez, o de nuevo al cambiar el código o `apps/api/models.json`. Desde la raíz del clon, inicia el contenedor en segundo plano:

```bash
docker run -d --rm --name cap-demo -p 8000:8000 -v "$PWD/artifacts/runs:/weights:ro" cap-anomaly-demo:cpu
```

Para pararlo:

```bash
docker stop cap-demo
```

Para ver los logs si algo falla:

```bash
docker logs -f cap-demo
```

Como lleva `--rm`, el contenedor se borra al pararlo y el mismo comando lo vuelve a crear. Los pesos quedan en `artifacts/runs`, fuera del contenedor.

Abre <http://localhost:8000> unos 20 s después de iniciarlo. Para guardar los pesos en otra carpeta, cambia la parte izquierda del `-v`, que debe conservar la estructura `<run-id>/weights.pt`. Si un archivo se copió mal, la huella no coincide y la página lo marca como no cargado.

## Cambiar a otros pesos

Cada entrenamiento crea una corrida nueva con su propio `run-id`, así que los pesos no se sobrescriben:

1. En la estación, sube el registro de la corrida nueva (`results/runs/<run-id>/`) con el flujo habitual de commit y push.
2. En el otro equipo, haz `git pull`, cambia el `run-id` del modelo en `apps/api/models.json` y copia su `weights.pt` como en el paso 1.
3. Reconstruye la imagen con el mismo `docker build`. Solo se rehacen las últimas capas, porque la imagen incluye la selección y los umbrales.

Reemplazar un `weights.pt` dentro de una carpeta existente no sirve: la huella ya no coincide con el registro y la API rechaza el archivo.

## Variables de entorno

| Variable | Valor por defecto | Uso |
| --- | --- | --- |
| `WEIGHTS_DIR` | `/weights` en Docker, `artifacts/runs` fuera | Carpeta con `<run-id>/weights.pt` |
| `RESULTS_DIR` | `results` | Registros y umbrales de las corridas |
| `MODELS_FILE` | `apps/api/models.json` | Selección de corridas |
| `MASK_FRACTION` | `0.02` | Fracción de píxeles que forma la máscara |
| `DEVICE` | `cuda` si está disponible, si no `cpu` | Dispositivo de inferencia |
