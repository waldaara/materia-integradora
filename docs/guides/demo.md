# Demo web de los diez modelos

La demo recibe una foto de una tapa y la pasa en paralelo por los cinco modelos no supervisados (PatchCore, EfficientAD-S, Dinomaly, DRAEM-Ref y SuperSimpleNet) y los cinco supervisados de E8 (SuperSimpleNet-sup, U-Net, DeepLabV3+, SegFormer y UPerNet). Además muestra los resultados del estudio en TEST y los análisis complementarios. Sirve para presentar los modelos; no reemplaza la evaluación de los cuadernos ni reproduce sus métricas.

La página tiene cuatro secciones:

| Sección | Contenido |
| --- | --- |
| Inspección | Veredicto conjunto, margen de cada modelo frente a su umbral y una tarjeta por modelo con la imagen, el mapa o la máscara. Un clic abre el visor con la imagen original, la capa elegida y las métricas de TEST del modelo. |
| Resultados | Mejores valores por métrica, dispersión de detección frente a localización, gráfica por métrica con intervalo t del 95 % y cada semilla, tabla completa ordenable y tabla de costo. |
| Análisis | Dice e IoU de los segmentadores, contrastes pareados de especificidad y sensibilidad con intervalo bootstrap, errores por fecha de captura y PatchCore con imagen completa frente a ventanas. |
| Método | Particiones, protocolo, definición de cada métrica y guía de lectura. |

| Ruta | Contenido |
| --- | --- |
| `apps/api/` | API FastAPI que carga los pesos y ejecuta la inferencia |
| `apps/api/models.json` | Corrida elegida para cada modelo |
| `results/studies/` | Resúmenes de TEST y análisis que la página muestra en Resultados y Análisis |
| `apps/web/` | Página estática (HTML, CSS y JS sin compilación) que sirve la misma API, con la tipografía Geist incluida en `fonts/` (licencia OFL) |
| `Dockerfile`, `compose.yaml` | Imagen de la demo y arranque con GPU |

## Qué modelos usa

`apps/api/models.json` fija una corrida de línea base por arquitectura. Por defecto es la semilla 17 de cada una, la primera de la configuración, elegida sin mirar TEST:

| Modelo | Corrida | Umbral (VAL) |
| --- | --- | ---: |
| PatchCore | `20261201T145039Z-67d86478` | 22,27 |
| EfficientAD-S | `20261201T160211Z-6a406e20` | 0,0617 |
| Dinomaly | `20261201T145236Z-64c03e87` | 0,0649 |
| DRAEM-Ref | `20261203T062139Z-1f93faa3` | 0,99987 |
| SuperSimpleNet | `20261209T183650Z-5f5546c2` | 0,301 |
| SuperSimpleNet-sup | `20261209T022058Z-96080711` | 0,704 |
| U-Net | `20261208T182838Z-584174a0` | 0,99987 |
| DeepLabV3+ | `20261208T184457Z-a8b1b218` | 0,954 |
| SegFormer | `20261208T190502Z-c2cd516e` | 0,825 |
| UPerNet | `20261208T193545Z-bfdd9187` | 0,924 |

Para usar otra semilla, cambia el identificador de corrida en ese archivo y reconstruye la imagen. La configuración y el umbral salen de `results/runs/<run-id>/`. Los pesos salen de `artifacts/runs/<run-id>/weights.pt` y la API comprueba su SHA-256 contra `weights_sha256` del registro antes de cargarlos.

## Cómo se interpreta la salida

- **Veredicto.** La tapa es defectuosa si `pred_score` alcanza el umbral de VAL que maximiza F1, igual que en la evaluación.
- **Veredicto conjunto.** Cuenta cuántos modelos marcan la tapa como defectuosa, en total y por familia. Es un resumen para la demo, no un ensamble evaluado.
- **Margen.** Distancia al umbral en órdenes de magnitud, recortada a ±3 en la gráfica: `log10(puntuación / umbral)` en PatchCore, EfficientAD-S y Dinomaly, y el mismo cociente con las odds `p / (1 − p)` en los modelos que puntúan con una probabilidad, porque cerca de 1 el cociente directo apenas cambia. Positivo es defectuosa; cuanto más lejos de cero, más claro el veredicto.
- **Capas.** La API devuelve la imagen que ve el modelo y su mapa en 8 bits; la página compone el mapa y la máscara en el navegador. Por eso la opacidad, el corte de probabilidad y la fracción marcada cambian al instante, sin volver a llamar a la API.
- **Mapa de calor.** En los segmentadores (U-Net, DeepLabV3+, SegFormer y UPerNet) es la probabilidad de defecto por píxel, sin normalizar. En el resto es el mapa del modelo normalizado entre su mínimo y su máximo en cada imagen: muestra *dónde* mira más el modelo, no *cuánto*, así que incluso una tapa normal tiene zonas cálidas. Se normaliza por imagen porque las escalas crudas varían mucho entre modelos, y el mapa de DRAEM-Ref está casi saturado cerca de 1 en toda la imagen.
- **Máscara.** Solo aparece si el veredicto es defectuosa. En los segmentadores marca los píxeles con probabilidad de al menos 0,5 (`PIXEL_PROBABILITY`). En el resto marca el 2 % de píxeles más altos del mapa normalizado (`MASK_FRACTION`). Ambos valores son los iniciales: los controles de la página los cambian entre 0,05 y 0,95 y entre 0,5 % y 15 %, y la tarjeta indica el área marcada. En ambos casos es una ayuda visual: el estudio no calibró un umbral por píxel y las métricas de localización de los cuadernos no usan esta máscara.
- **Encuadre.** La superposición se dibuja sobre la imagen que ve el modelo, con su redimensionado (256 px, o 448 px y recorte central de 392 px en Dinomaly).

## API

| Método y ruta | Respuesta |
| --- | --- |
| `GET /api/models` | Dispositivo, valores iniciales de la máscara y, por modelo, etiqueta, corrida, umbral, preprocesamiento, si está cargado y sus métricas medias de TEST |
| `POST /api/predict` | Para la imagen del campo `file`: `views`, con lo que ve cada preprocesamiento en JPEG, una sola vez aunque lo compartan varios modelos; `server_ms`, el tiempo total en el servidor; y por modelo, puntuación, umbral, veredicto, margen, tiempo de inferencia, `view` (la clave de su vista) y `level` (PNG en escala de grises del mapa: probabilidad en los segmentadores y mapa normalizado en el resto) |
| `GET /api/study` | Tablas del estudio en JSON: `summary`, `runs`, `by_date`, `paired`, `overlap` y `windows`, con las corridas de cada plan. Sale de `results/studies/<huella>/` y solo existe si todas las corridas de `models.json` comparten la misma huella de conjunto |

## Ejecutar en la estación Windows con GPU

Hace falta Docker Desktop con el motor WSL 2. El controlador NVIDIA de la estación ya expone CUDA a WSL. Desde la raíz del clon, en PowerShell:

```powershell
git switch main
git pull
$runs = (Get-Content apps\api\models.json | ConvertFrom-Json).PSObject.Properties.Value
foreach ($r in $runs) { "{0}  {1}" -f $r, (Test-Path "artifacts\runs\$r\weights.pt") }
docker compose up --build
```

Las diez líneas deben mostrar `True`. La primera construcción descarga PyTorch con CUDA 12.4 y los backbones de PatchCore, Dinomaly y SuperSimpleNet, así que tarda varios minutos. Después abre <http://localhost:8000>. La línea de estado de la página indica el dispositivo (`cuda`) y si falta algún modelo. `compose.yaml` monta `artifacts\runs` como `/weights` en modo lectura; los pesos nunca entran en la imagen ni en Git.

Para abrirla desde otro equipo de la red, usa `http://<ip-de-la-estación>:8000` y permite el puerto 8000 en el firewall de Windows.

## Ejecutar en un equipo sin GPU (por ejemplo, el Mac)

La imagen también funciona con PyTorch para CPU, sin depender de la estación. En un Mac con Apple Silicon, cada modelo tarda entre 0,25 y 1,9 s por imagen en CPU y, como corren en paralelo, la página responde en unos 2 s. Docker no usa la GPU de Apple.

### 1. Copiar los pesos una sola vez

Solo se necesitan los diez `weights.pt` de `apps/api/models.json` (unos 1,8 GB), no todas las corridas. Si ya copiaste los cuatro originales, el mismo comando copia los seis nuevos. Van en la misma ruta que en la estación: `artifacts/runs/<run-id>/weights.pt`, dentro del clon. `artifacts/` está en `.gitignore`, así que nunca entran en Git. Desde la raíz del clon, cambia `<ip-de-la-estación>` y ejecuta:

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
| `MASK_FRACTION` | `0.02` | Fracción de píxeles que forma la máscara de los modelos sin mapa calibrado |
| `PIXEL_PROBABILITY` | `0.5` | Probabilidad por píxel a partir de la cual un segmentador marca defecto |
| `DEVICE` | `cuda` si está disponible, si no `cpu` | Dispositivo de inferencia |
