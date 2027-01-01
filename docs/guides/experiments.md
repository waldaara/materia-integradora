# Ejecutar y evaluar las arquitecturas

La autoridad metodológica es el [protocolo de selección y evaluación, versión 1.1](../context/architecture-selection-and-evaluation-protocol-v1.1.pdf). Las cuatro arquitecturas del protocolo usan las implementaciones de Anomalib. La línea base supervisada de E8 añade SuperSimpleNet en sus dos modos y cuatro segmentadores de `segmentation_models_pytorch`. Todos comparten los cargadores, la calibración y el evaluador. [Modelos de Anomalib](https://anomalib.readthedocs.io/en/latest/markdown/guides/reference/models/image/index.html)

## Una corrida por vez

Abre `notebooks/models/<model>/run.ipynb`, selecciona `RUN_STAGE` (`preflight` por defecto) y `RUN_SEED` (primera semilla por defecto), y ejecuta todas las celdas. El identificador impreso corresponde a un directorio nuevo en `artifacts/runs/`. Usa un kernel nuevo al cambiar de modelo. Una corrida fallida conserva `record.json` con la causa. Tras corregirla, el nuevo intento obtiene otro identificador.

| Carpeta | Ajuste nativo | Configuración inicial y evidencia |
| --- | --- | --- |
| `patchcore` | Banco de memoria con normales reales | WRN50-2, capas 2 y 3, coreset 0,10, FP32, 256 × 256. Registra los bytes del banco. Si hace falta, reduce el coreset y repite el preflight. |
| `efficientad-s` | Docente, alumno y autocodificador | Variante pequeña, lote 1, 256 × 256. Imagenette cumple su papel auxiliar en el método original. Presupuesto inicial de 70 000 pasos. |
| `draem-ref` | Reconstrucción y discriminación | Lote 1, 256 × 256, normales reales y síntesis procedural DTD. Presupuesto inicial de 700 épocas. |
| `dinomaly` | Reconstrucción de características DINOv2 | ViT-Base/14 con registros, lote 1, redimensionado a 448 y recorte central de 392, 5 000 pasos, FP32. |
| `supersimplenet` | Anomalías sintéticas en el espacio de características | E8. WRN50-2 con pesos torchvision V1, capas 2 y 3, lote 8, 300 épocas, 256 × 256. Solo normales. Anomalib recomienda lote 32, pero en la 2080 Ti la variante supervisada no cabe: con 32 Windows desbordó 5,7 GB a memoria compartida y con 16 seguía ocupando 10,5 GB más 0,4 GB compartidos; en ambos casos la corrida pasó de 2 h sin terminar. |
| `supersimplenet-sup` | La misma red con supervisión | E8. Igual que la anterior, pero entrena también con las defectuosas de TRAIN y sus máscaras. |
| `unet` | Segmentación supervisada | E8. ResNet-34 de ImageNet, lote 8, 50 épocas, 256 × 256, BCE + Dice. |
| `deeplabv3plus` | Segmentación supervisada | E8. ResNet-50 de ImageNet, lote 8, 50 épocas, 256 × 256, BCE + Dice. |
| `segformer` | Segmentación supervisada con transformador | E8. MiT-B2 de ImageNet, lote 8, 50 épocas, 256 × 256, BCE + Dice. |
| `upernet` | Segmentación supervisada | E8. ConvNeXt-Tiny de ImageNet, lote 8, 50 épocas, 256 × 256, BCE + Dice. |

En el paquete de Anomalib 2.6.2, el constructor de Dinomaly convierte el modelo a BF16 cuando su argumento interno es `float16`. Por eso la configuración conserva `params.precision = "float32"`. El entrenador usa `precision = "32-true"`: con `"16-mixed"`, el benchmark de *bottle* terminó con pérdida `nan` y puntuaciones no finitas, mientras que en FP32 aprobó con 2,1 GiB de memoria reservada ([informe](../reports/2026-12-baseline-results.md)). Si Base falla o deja poco margen, guarda el registro, cambia exclusivamente `encoder_name` a `vit_small_patch14_reg4_dinov2` y repite E0 tras reiniciar el kernel. Congela el encoder antes de las corridas definitivas. [Distribución de referencia](https://pypi.org/project/anomalib/2.6.2/)

### E0 y nivel A. Factibilidad y referencia pública

1. Ejecuta `preflight` con la primera semilla para cada arquitectura. Usa hasta ocho imágenes por partición y clase de MVTec AD, una época, ajuste e inferencia. Revisa el registro, memoria reservada y tiempos. El techo operativo configurado es 9,5 GiB de memoria CUDA reservada por PyTorch. Comprueba también la ocupación total en `nvidia-smi`, que incluye el escritorio y otros procesos. El banco completo de PatchCore puede requerir más memoria que esta muestra.
2. Ejecuta `benchmark` para comparar implementaciones en la categoría pública completa. Se reserva para VAL una de cada diez imágenes normales de TRAIN en orden de nombre. El percentil 95 de sus puntuaciones fija el umbral público. TEST público mantiene su partición oficial. Las métricas por píxel del benchmark usan la vista nativa. Revisa `public-test/metrics.json` antes de pasar a tapas.
3. Documenta en `docs/reports/` la referencia publicada **por categoría**, encoder, resolución, cantidad de normales, coreset o pasos, definición de las métricas y diferencia en puntos porcentuales. Este reparto retiene normales para calibrar EfficientAD y el umbral; decláralo al comparar con una referencia entrenada con el 100 %. Una reproducción comparable dentro de dos puntos es el objetivo del protocolo. Una tabla global de todas las categorías o un resultado de ViT-Base no sirven de referencia equivalente para una corrida individual de ViT-Small.

### E1 y E6. Baselines reales y evaluación final

1. Congela los datos con el [procedimiento de auditoría](dataset.md). Para cada modelo ejecuta `baseline` con las semillas de su JSON: 17, 29 y 43, salvo DRAEM-Ref, que usa 17, 43 y 61 porque la semilla 29 divergió a `nan` en dos intentos. Una semilla de reemplazo se fija antes de ver sus resultados y obliga a repetir el preflight y el benchmark de ese modelo. Entrena con normales de TRAIN. Usa el último estado del presupuesto elegido. El umbral de imagen maximiza F1 en VAL; en empates, elige el umbral más bajo. Conserva `weights.pt`, `threshold.json`, las predicciones de VAL y el registro.
2. Abre `notebooks/evaluation/01-final-test.ipynb`. Revisa la tabla y coloca en `selected_runs` los doce identificadores definitivos. El cuaderno congela la selección, los pesos, umbrales y metadatos antes de calcular métricas sobre el único TEST real. Un reinicio retoma la misma selección y omite las evaluaciones ya terminadas.
3. Abre `02-report.ipynb`. Obtendrás métricas por corrida, media, desviación estándar muestral e intervalo t del 95 % por arquitectura sobre tres semillas. La galería muestra hasta cuatro errores por corrida. Interpreta el tamaño de muestra y examina los casos con falsos positivos y falsos negativos; una media por sí sola es insuficiente.

Las puntuaciones por imagen producen I-AUROC, I-AP, F1, precisión y sensibilidad. Para las tapas, el evaluador mide la localización sobre el mismo rectángulo central que ve Dinomaly. Proyecta todas las máscaras originales en esa región con vecino más cercano, y los mapas con interpolación bilineal. Usa histogramas de 65 536 niveles para aproximar P-AUROC, P-AP y AU-PRO con límite de falsos positivos 0,30 y componentes de ocho vecinos. Procesa un mapa a la vez. Cuenta cuántas imágenes positivas pierden todos sus píxeles de defecto. El conteo no mide pérdidas parciales. Una pérdida de defectos periféricos debe figurar en el informe junto a los resultados de localización.

El evaluador cronometra el modelo PyTorch con lote 1, diez llamadas de calentamiento y sincronización CUDA. La ventana excluye lectura de disco, preprocesamiento en CPU y copia de la entrada. Informa p50, p95 y rendimiento en imágenes/s para ese mismo alcance. El registro de ajuste recoge los picos de memoria asignada y reservada; el TEST toma un nuevo pico de inferencia. Si se ensaya otro motor, registra su nombre y reporta sus medidas por separado.

### E8. Efecto de la supervisión

Este bloque extiende el protocolo 1.1, que solo contempla aprendizaje con normales. Responde si las 563 tapas defectuosas de TRAIN, con sus máscaras, mejoran la detección y la localización frente a las cuatro arquitecturas no supervisadas. Declara la extensión en el informe como tal.

- **SuperSimpleNet en dos modos.** Misma red, misma configuración y mismas semillas; solo cambia `params.supervised`. Con 300 épocas, el número de pasos cambia de 3 300 a 24 300. El contraste incluye una diferencia de presupuesto. La variante sin supervisión sigue el flujo completo: preflight, benchmark y baseline.
- **Cuatro segmentadores supervisados.** U-Net, DeepLabV3+, SegFormer y UPerNet comparten el entrenamiento: pérdida BCE + Dice sobre la máscara binaria de defecto, AdamW con tasa 1e-4, sin aumento de datos y el estado de la última época. La puntuación de imagen es el máximo del mapa de probabilidad. Así el umbral, I-AUROC y las métricas por píxel se calculan igual que en los modelos de Anomalib.
- **Resolución.** Todos usan 256 × 256, igual que PatchCore, EfficientAD-S y DRAEM, para que la comparación no mezcle supervisión y resolución. Si se estudia la resolución, cambia `resize` en el JSON y repite el preflight.
- **Etapas.** Los modelos supervisados pasan de preflight a baseline. El benchmark de MVTec AD no aplica porque su TRAIN no tiene defectos. El preflight usa la misma muestra pública y solo comprueba memoria, ajuste e inferencia.
- **Evaluación final.** En `01-final-test.ipynb`, `02-report.ipynb` y `04-robustness.ipynb`, usa `STUDY=supervision`. Este estudio congela su propia selección de 18 corridas en `artifacts/final/<hash>/supervision/` y exporta a `results/studies/<hash>/supervision/`. El estudio original de las cuatro arquitecturas queda intacto.

Al añadir E8 cambiaron el código compartido y `uv.lock`. Las evidencias de preflight y benchmark anteriores ya no valen para corridas nuevas de las cuatro arquitecturas originales, pero sus resultados congelados siguen siendo válidos. La evaluación final conserva las corridas que ya tienen métricas. Las ablaciones y la síntesis se anclan a la referencia histórica por configuración, semilla, GPU, huella del conjunto y huellas de los archivos del plan publicado. Un cambio de código compartido afecta a las evidencias para entrenamientos nuevos. Conserva la revisión de Git de cada bloque al comparar.

### E2–E5 y E7. Preguntas adicionales

| Bloque | Cuaderno y comparación |
| --- | --- |
| E2 | `evaluation/03-ablations.ipynb`. Compara 10, 25, 50 y 100 % de las normales con subconjuntos anidados por semilla. Registra las imágenes usadas y compara primero en VAL. |
| E3 | `models/draem-ref/synthetic-study.ipynb`. Audita procedencia, máscaras y cobertura de defectos de los pares sintéticos. Adjunta la revisión visual de realismo y diversidad. |
| E4 | El mismo cuaderno entrena `draem-project` y opcionalmente `draem-mixed`. Todas las variantes ven una anomalía en el 50 % de los pasos, igual que DRAEM-Ref, para que el delta mida el tipo de anomalía y no su cantidad. En la rama del proyecto, la anomalía es un par generado elegido al azar y el objetivo de reconstrucción es su tapa base. En la mixta, la mitad de esas anomalías es procedural y la otra mitad son pares. Congela las corridas y calcula deltas por semilla frente a DRAEM-Ref con el mismo TEST. |
| E5 | `evaluation/03-ablations.ipynb`. Compara aumento horizontal activado/desactivado usando todas las normales. Documenta por qué la simetría es válida para la cámara. |
| E7 | `evaluation/04-robustness.ipynb`. Conserva los errores por captura. `evaluation/05-capture-dates.ipynb` agrupa ambas tablas de v4 por fecha y calcula intervalos pareados de sensibilidad y especificidad. Las celdas sin denominador quedan vacías. |
| E8 | `models/supersimplenet*/` y los cuatro segmentadores. Ver la sección anterior. |

### Selección de las variantes de entrenamiento (E9)

La exploración se hizo con la semilla 17 y solo en VAL. Se compararon AU-PRO, P-AP, Dice e I-AUROC; no se usó TEST. Las variantes conservan la arquitectura, los pesos iniciales y las 50 épocas de su línea base. TEST ya se había observado en E1 y E8, así que E9 es un análisis posterior.

| Variante (semilla 17, VAL) | I-AUROC | P-AP | AU-PRO | Dice | Decisión |
|---|---|---|---|---|---|
| `unet` (línea base) | 0,965 | 0,499 | 0,726 | 0,552 | Referencia |
| `unet-r512` | 0,969 | 0,533 | 0,759 | 0,604 | No elegida |
| `unet-r512-aug` | 0,980 | 0,582 | 0,836 | 0,608 | No elegida |
| `unet-r768` | 0,785 | 0,579 | 0,834 | 0,627 | No elegida: cae I-AUROC |
| `unet-r768-aug` | 0,993 | 0,616 | 0,860 | 0,615 | **Elegida** |
| `unet-r768-aug-cos` | 0,982 | 0,610 | 0,848 | 0,629 | No elegida: solo mejora Dice |
| `segformer` (línea base) | 0,953 | 0,531 | 0,707 | 0,543 | Referencia |
| `segformer-r512` | 0,987 | 0,583 | 0,785 | 0,611 | No elegida |
| `segformer-r512-aug` | 1,000 | 0,603 | 0,842 | 0,609 | **Elegida** |
| `segformer-r768` | 1,000 | 0,607 | 0,831 | 0,635 | No elegida: mayor costo y menor AU-PRO |
| `segformer-r768-aug` | 1,000 | 0,589 | 0,842 | 0,611 | No elegida: iguala a 512 con el doble de tiempo |
| `patchcore` (línea base) | 0,843 | 0,069 | 0,281 | 0,132 | Referencia |
| `patchcore-r512` | 0,867 | 0,125 | 0,401 | 0,213 | **Elegida** |
| `dinomaly` (línea base) | 0,906 | 0,157 | 0,468 | 0,228 | Referencia |
| `dinomaly-r672` | 0,901 | 0,223 | 0,577 | 0,309 | **Elegida**: mejora la localización, no la detección |

Las variantes de 768 usan lote 4, de modo que el tamaño de lote y el número de pasos también cambian. Una sola semilla no permite separar diferencias pequeñas entre variantes; por eso las elegidas se repiten con las semillas 29 y 43. No se entrenaron `segformer-r768-aug-cos` ni las demás variantes con coseno a 512, porque el coseno no mejoró de forma consistente en U-Net.

La receta común de 512 px con aumento se extiende a DeepLabV3+ y UPerNet (`deeplabv3plus-r512-aug` y `upernet-r512-b4-aug`) con las tres semillas, sin exploración propia. UPerNet usa lote 4: con lote 8 ocupó 11,0 de los 11,3 GB de la GPU y se detuvo tras más de cinco horas sin terminar. Ese intento no produjo métricas.

Promedio de tres semillas en VAL. Cada celda muestra la línea base y la variante elegida:

| Variante elegida | I-AUROC | P-AP | AU-PRO | Dice |
|---|---|---|---|---|
| `unet-r768-aug` | 0,987 → 0,989 | 0,505 → 0,620 | 0,702 → 0,855 | 0,562 → 0,623 |
| `segformer-r512-aug` | 0,950 → 0,996 | 0,530 → 0,592 | 0,717 → 0,827 | 0,542 → 0,607 |
| `deeplabv3plus-r512-aug` | 0,957 → 0,998 | 0,533 → 0,551 | 0,715 → 0,805 | 0,546 → 0,591 |
| `upernet-r512-b4-aug` | 0,973 → 0,988 | 0,506 → 0,593 | 0,660 → 0,829 | 0,540 → 0,614 |
| `patchcore-r512` | 0,849 → 0,868 | 0,069 → 0,125 | 0,282 → 0,401 | 0,132 → 0,213 |
| `dinomaly-r672` | 0,904 → 0,904 | 0,155 → 0,226 | 0,468 → 0,576 | 0,227 → 0,309 |

AU-PRO y Dice superan a la línea base en las 18 comparaciones por semilla. No ocurre lo mismo con I-AUROC, que no cambia en Dinomaly y baja en la semilla 43 de U-Net (0,999 → 0,980). En la semilla 43 de DeepLabV3+, P-AP baja (0,543 → 0,523) y AU-PRO sube poco (0,725 → 0,748). Estos promedios son de VAL y no sustituyen la evaluación en TEST.

`evaluation/08-variants.ipynb` congeló y evaluó una vez en TEST los bloques E2, E5 y E9 el 31 de diciembre de 2026. `evaluation/09-scarcity.ipynb` calcula la curva y el ANOVA de H3 a partir de la tabla congelada. Las cuatro variantes de E4 se evaluaron una vez entre el 31 de diciembre de 2026 y el 1 de enero de 2027. Los resultados están en el [informe](../reports/2026-12-scarcity-and-training-results.md).

Los experimentos de escasez y aumento generan resultados de exploración en VAL. Antes de elevar una variante al análisis final de tesis, registra la hipótesis y congela su propia selección y condiciones de comparación.

## Continuar en la estación Windows

Desde la raíz del repositorio, con el usuario `Materia Integradora`, ejecuta `git status --short` y `git pull --ff-only`. Si hay cuadernos editados localmente, conserva esos cambios antes de integrar. Mantén `data/`, `artifacts/runs/`, `artifacts/final/` y `artifacts/logs/` en su sitio. Con E1 y E8 completos no hay que regenerar planes, descargar datos ni repetir los entrenamientos.

Para obtener Dice e IoU usa este bloque de PowerShell. En una segunda ejecución cambia solo `$nb` a `notebooks\evaluation\07-patchcore-windows.ipynb` para comparar ventanas en VAL. Espera a que termine cada proceso antes de iniciar el siguiente. El registro tiene un nombre nuevo por ejecución.

```powershell
$repo = (Get-Location).Path
$uv = (Get-Command uv).Source
$nb = 'notebooks\evaluation\06-overlap.ipynb'
$options = ''
$tag = [IO.Path]::GetFileNameWithoutExtension($nb)
New-Item -ItemType Directory -Force "$repo\artifacts\logs" | Out-Null
$log = "$repo\artifacts\logs\$tag-$(Get-Date -Format yyyyMMdd-HHmmss).log"
$cmd = "cmd /d /c set PYTHONUNBUFFERED=1&& set PYTHONUTF8=1&& set MPLBACKEND=Agg&& $options`"$uv`" run --locked ipython `"$nb`" > `"$log`" 2>&1"
$job = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine=$cmd; CurrentDirectory=$repo}
if ($job.ReturnValue -ne 0) { throw "No se pudo iniciar el proceso. Código $($job.ReturnValue)" }
$job.ProcessId
Get-Content -LiteralPath $log -Wait -Tail 20 -Encoding UTF8
```

`Ctrl+C` deja de seguir el log. El código de WMI confirma el arranque. Revisa el final del log para comprobar el resultado.

- `06-overlap` lee los 87 mapas `.npz` de cada corrida de los cuatro segmentadores. Suma TP, FP y FN de píxeles con corte fijo 0,5, sin filtrar por decisión de imagen. Exporta `results/studies/<hash>/supervision/overlap.csv`. Requiere los mapas locales. Los promedios de GitHub no los sustituyen.
- `07-patchcore-windows` carga los tres pesos originales y compara en VAL la vista completa con cuatro ventanas solapadas. La escala de las ventanas puede diferir del banco de normales. Exporta `results/studies/<hash>/validation/patchcore-windows.csv`. Los mapas temporales se eliminan al terminar.
- `05-capture-dates` ya se ejecutó sobre las tablas publicadas. No requiere GPU.

Los tres cuadernos se ejecutaron el 15 de diciembre de 2026 y sus tablas están publicadas. Los resultados y su lectura están en las secciones 7 y 8 del [informe](../reports/2026-12-baseline-results.md). Repetirlos sobrescribe los mismos CSV; hazlo solo para auditar.

### E3 y E4 con pares externos

Prepara [los pares aceptados](dataset.md#pares-sintéticos-para-e3-y-e4). Usa el bloque anterior con estas dos líneas en lugar de las asignaciones de `$nb` y `$options`. Los valores se pasan dentro de `cmd` porque el proceso de WMI puede tener otro entorno.

```powershell
$nb = 'notebooks\models\draem-ref\synthetic-study.ipynb'
$options = 'set SYNTHETIC_ACTION=audit&& '
```

La auditoría devuelve la cobertura y la huella de los pares. Revisa el realismo y la correspondencia de las máscaras antes de entrenar. Conserva idéntico `pairs.csv` para todas las semillas. Después sustituye `$options` para cada corrida.

```powershell
$options = 'set SYNTHETIC_ACTION=train&& set SYNTHETIC_VARIANT=unet-project&& set RUN_SEED=17&& '
```

| Variante | Semillas | Referencia y presupuesto |
| --- | --- | --- |
| `draem-project` | 17, 43, 61 | DRAEM-Ref con pares externos en la rama anómala, 59 500 pasos |
| `draem-mixed` | 17, 43, 61 | Contraste adicional que mezcla ambas fuentes, 59 500 pasos |
| `unet-project` | 17, 29, 43 | U-Net con las 648 reales más los pares, 4 050 pasos |
| `segformer-project` | 17, 29, 43 | SegFormer con las 648 reales más los pares, 4 050 pasos |

Los segmentadores mezclan las imágenes al azar y descartan el lote incompleto. Mantener los pasos reduce la exposición relativa a imágenes reales. El registro conserva el número de pares, su fracción en el conjunto y la corrida de referencia. Los tiempos reales de E1 y E8 orientan el presupuesto, aunque la carga de imágenes sintéticas puede cambiarlo.

Al cerrar una variante, sustituye los tres identificadores por sus corridas aprobadas antes de la evaluación. No combines variantes en una selección.

```powershell
$options = 'set SYNTHETIC_ACTION=evaluate&& set SYNTHETIC_VARIANT=unet-project&& set SELECTED_RUNS=RUN17,RUN29,RUN43&& '
```

Se congela un plan nuevo en `synthetic/<pair_hash>/<variant>/` bajo la carpeta del estudio correspondiente. La carpeta usa los primeros 12 caracteres de la huella, porque Windows limita las rutas a 260. Se exportan el plan, las métricas y `paired-deltas.csv` con el valor de cada variante menos su control por semilla. No se sobrescriben E1 ni E8. Publica solo los registros y las tablas de `results/`. Los tres deltas por semilla no son un intervalo de confianza por pieza.

## Cuánto tiempo reservar

Medias del tiempo de ajuste de las tres semillas en la RTX 2080 Ti, según las tablas de [E1 y E8](../reports/2026-12-baseline-results.md). Se excluyen los preparativos, la calibración posterior y la evaluación final.

| Configuración | Ajuste por semilla |
| --- | ---: |
| PatchCore | 17 s |
| EfficientAD-S | 5 h 02 min |
| Dinomaly | 22 min 42 s |
| DRAEM-Ref | 3 h 58 min |
| SuperSimpleNet normal | 28 min 54 s |
| SuperSimpleNet supervisado | 2 h 03 min |
| U-Net | 4 min 58 s |
| SegFormer | 9 min 42 s |
| DeepLabV3+ | 6 min 11 s |
| UPerNet | 13 min 52 s |

A los tiempos de los controles, tres semillas de U-Net y tres de SegFormer suman unos 44 minutos. Tres semillas de DRAEM suman unas 11 h 55 min por variante. Reserva tiempo adicional para leer los pares sin caché y calcular métricas. El costo de la síntesis externa todavía no está medido.
