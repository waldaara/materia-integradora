# Resultados de E0, E1 y E6: factibilidad, líneas base y eficiencia

Informe de avance del 3 de diciembre de 2026. Resume las corridas ejecutadas entre el 1 y el 3 de diciembre en la estación Windows (RTX 2080 Ti de 11 GB, controlador 610.88, Python 3.11.18, PyTorch 2.6.0+cu124, Anomalib 2.6.2, Lightning 2.6.6). Los registros completos están en [`results/runs/`](../../results/runs/) y las tablas del estudio en [`results/studies/b69ff276…/`](../../results/studies/b69ff276d5771cb182e7a048a30fc6034ade77a58f86bdbb2d731729b32605be/).

## 1. Datos

| Elemento | Valor |
| --- | --- |
| Fuente | Roboflow, proyecto `tinplate-lid-dataset-defective`, versión 4, exportación `coco-segmentation` |
| Huella del conjunto congelado | `b69ff276d5771cb182e7a048a30fc6034ade77a58f86bdbb2d731729b32605be` |
| Clases | `defective` como defecto; `Tinplate-Lid-Dataset-defective` ignorada (clase padre de Roboflow) |
| Máscaras | Todas las anotaciones de defecto son polígonos de segmentación |

| Partición | Normales | Defectuosas | Total |
| --- | ---: | ---: | ---: |
| TRAIN | 85 | 563 | 648 |
| VAL | 15 | 98 | 113 |
| TEST | 12 | 75 | 87 |

Las tapas defectuosas de TRAIN no intervienen en ningún ajuste: los cuatro modelos aprenden solo de las 85 normales, como fija el protocolo. VAL fija el umbral de imagen y TEST se usó una sola vez para la evaluación final.

### Decisiones y limitaciones de la partición

- **Se conservó la división de Roboflow.** Es la fuente de verdad del proyecto y no se volvió a dividir.
- **Un grupo por imagen de origen.** El campo `group_id` toma el nombre de la captura antes del sufijo `.rf.` de Roboflow. Ninguna captura de origen aparece en dos particiones.
- **Las sesiones de captura se reparten entre particiones.** El nombre de cada archivo trae la fecha de captura. La sesión del 12/07/2024 aparece en TRAIN, VAL y TEST con fotos tomadas a minutos de distancia. Esto no cumple la regla del protocolo de agrupar por sesión y debe declararse como amenaza a la validez interna: los resultados pueden ser optimistas frente a una sesión nueva.
- **Las normales de VAL y TEST vienen todas de la sesión del 12/07/2024.** TRAIN tiene 73 normales de esa fecha y 12 del 17/06/2024.
- **TEST tiene solo 12 normales.** Una diferencia de pocas milésimas en I-AUROC equivale a reordenar una o dos imágenes y no debe interpretarse como ventaja.
- **La etiqueta normal es "sin anotación de defecto".** Se derivó de las anotaciones de Roboflow y no tuvo una segunda revisión independiente.

| Fecha de captura | TRAIN normal | TRAIN defecto | VAL normal | VAL defecto | TEST normal | TEST defecto |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 21/05/2024 | 0 | 46 | 0 | 0 | 0 | 36 |
| 17/06/2024 | 12 | 131 | 0 | 0 | 0 | 9 |
| 12/07/2024 | 73 | 386 | 15 | 98 | 12 | 30 |

## 2. E0: factibilidad y referencia pública

Los cuatro modelos aprobaron el preflight con un pico de memoria reservada muy por debajo del techo de 9,5 GiB.

| Modelo | Preflight | Benchmark MVTec AD *bottle* | I-AUROC | P-AUROC | AU-PRO | P-AP | Ajuste |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| PatchCore | PASS | `f226cc71` PASS | 1,000 | 0,985 | 0,944 | 0,770 | 39 s |
| EfficientAD-S | PASS | `c25ffc09` PASS | 1,000 | 0,985 | 0,950 | 0,828 | 2 h 45 min |
| Dinomaly (FP32) | PASS | `05face26` PASS | 1,000 | 0,991 | 0,968 | 0,866 | 17 min |
| DRAEM-Ref (semillas 17/29/43) | PASS | `845e64f1` PASS | 0,765 | 0,932 | 0,828 | 0,531 | 6 h 34 min |
| DRAEM-Ref (semillas 17/43/61) | PASS | `22ed7b11` PASS | 0,944 | 0,928 | 0,818 | 0,495 | 6 h 22 min |

El reparto público reserva una de cada diez normales de TRAIN para VAL, por lo que no es idéntico al de los artículos, que entrenan con el 100 %. La comparación numérica con las tablas por categoría de cada artículo queda en la sección 6.

DRAEM-Ref obtuvo resultados muy distintos en dos benchmarks con la misma semilla de ajuste (17) y la misma configuración de entrenamiento: solo cambió la lista de semillas del JSON. La diferencia de I-AUROC (0,765 frente a 0,944) indica que el entrenamiento de DRAEM no es determinista en esta GPU y que su varianza es alta incluso en *bottle*.

## 3. E1: líneas base en TEST

Media ± desviación estándar muestral de tres semillas. Umbral fijado en VAL maximizando F1.

| Modelo | I-AUROC | I-AP | F1 | Precisión | Exhaustividad | P-AUROC | P-AP | AU-PRO (FPR ≤ 0,30) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dinomaly | **0,997 ± 0,001** | **1,000 ± 0,000** | **0,985 ± 0,004** | **0,974 ± 0,013** | 0,996 ± 0,008 | **0,820 ± 0,001** | **0,113 ± 0,002** | 0,283 ± 0,005 |
| EfficientAD-S | 0,996 ± 0,002 | 0,999 ± 0,000 | 0,980 ± 0,007 | 0,966 ± 0,007 | 0,996 ± 0,008 | 0,756 ± 0,012 | 0,038 ± 0,010 | 0,336 ± 0,028 |
| PatchCore | 0,987 ± 0,003 | 0,998 ± 0,000 | 0,970 ± 0,004 | 0,949 ± 0,012 | 0,991 ± 0,008 | 0,704 ± 0,000 | 0,053 ± 0,000 | 0,194 ± 0,006 |
| DRAEM-Ref | 0,959 ± 0,027 | 0,993 ± 0,005 | 0,938 ± 0,016 | 0,883 ± 0,028 | **1,000 ± 0,000** | 0,720 ± 0,063 | 0,032 ± 0,014 | **0,356 ± 0,137** |

![Variación entre semillas del I-AUROC en TEST](../../results/studies/b69ff276d5771cb182e7a048a30fc6034ade77a58f86bdbb2d731729b32605be/image-auroc.png)

### Lectura

- **Detección por imagen.** Las cuatro arquitecturas separan bien las tapas defectuosas. Dinomaly y EfficientAD-S quedan prácticamente empatados. Con 12 normales en TEST, sus intervalos se solapan y no hay un ganador claro. PatchCore queda algo por debajo. DRAEM-Ref es el más bajo y el más variable entre semillas (0,940 a 0,990).
- **Localización por píxel.** Es débil en todas las arquitecturas: P-AP de 0,03 a 0,11 y AU-PRO de 0,19 a 0,36. Los modelos detectan la tapa defectuosa, pero sus mapas coinciden poco con las máscaras anotadas. En el benchmark público los mismos modelos alcanzan AU-PRO de 0,82 a 0,97, lo que apunta al dominio de tapas más que a la implementación. Hipótesis pendientes de revisar con la galería de errores: defectos pequeños frente a la resolución de entrada (256 o 392 px), máscaras con más detalle del que el modelo resuelve, o normales con variación propia que los mapas marcan como anómala.
- **Ningún defecto quedó fuera del campo común de evaluación** (`outside_roi = 0` en todas las corridas).
- **DRAEM-Ref obtiene el mejor AU-PRO medio, pero con una desviación de 0,137.** Va de 0,249 a 0,510 según la semilla, así que su localización no es reproducible con este presupuesto.

| Modelo | Semilla | I-AUROC | F1 | P-AUROC | AU-PRO |
| --- | ---: | ---: | ---: | ---: | ---: |
| PatchCore | 17 / 29 / 43 | 0,988 / 0,983 / 0,989 | 0,968 / 0,974 / 0,967 | 0,704 / 0,704 / 0,704 | 0,194 / 0,188 / 0,200 |
| Dinomaly | 17 / 29 / 43 | 0,998 / 0,997 / 0,998 | 0,987 / 0,980 / 0,987 | 0,819 / 0,818 / 0,821 | 0,282 / 0,278 / 0,288 |
| EfficientAD-S | 17 / 29 / 43 | 0,998 / 0,996 / 0,994 | 0,987 / 0,980 / 0,974 | 0,764 / 0,762 / 0,742 | 0,360 / 0,343 / 0,304 |
| DRAEM-Ref | 17 / 43 / 61 | 0,947 / 0,990 / 0,940 | 0,955 / 0,932 / 0,926 | 0,648 / 0,758 / 0,754 | 0,249 / 0,510 / 0,307 |

## 4. E6: costo computacional

Latencia del modelo PyTorch con lote 1, tras diez llamadas de calentamiento, sin lectura de disco ni preprocesamiento.

| Modelo | Latencia p50 | Latencia p95 | Imágenes/s | Memoria reservada en ajuste | Ajuste por semilla |
| --- | ---: | ---: | ---: | ---: | ---: |
| PatchCore | 24,8 ms | 43,8 ms | 34,4 | 1,35 GiB | 17 s |
| EfficientAD-S | 40,9 ms | 45,1 ms | 28,2 | 0,45 GiB | 5 h 02 min (70 000 pasos) |
| Dinomaly | 42,7 ms | 51,8 ms | 23,2 | 2,10 GiB | 23 min (5 000 pasos) |
| DRAEM-Ref | 72,1 ms | 84,3 ms | 15,5 | 3,04 GiB | 3 h 58 min (59 500 pasos) |

## 5. Desviaciones del protocolo

1. **Dinomaly en FP32 en vez de FP16 mixto.** El benchmark con `precision = "16-mixed"` (`c761f462`) terminó con pérdida `nan` y puntuaciones no finitas. Con `"32-true"` pasaron el preflight y el benchmark, y la memoria siguió muy por debajo del techo (2,1 GiB). La causa más probable es un desborde numérico en FP16, pero el registro no lo confirma. Se mantuvo ViT-Base; no hizo falta pasar a ViT-Small. Commit `11adbb7`.
2. **DRAEM-Ref con semillas 17, 43 y 61.** La semilla 29 divergió a `nan` en dos intentos de línea base (`ee618917` y `c50ccb2f`), mientras 17 y 43 aprobaron. La semilla 61 se fijó antes de ver resultados con ella. Al cambiar la configuración se repitieron el preflight, el benchmark y las tres semillas de DRAEM. Las otras tres arquitecturas conservan 17, 29 y 43. Commit `8244c43`. La inestabilidad de DRAEM (1 de 3 semillas originales) es un resultado en sí mismo.
3. **Partición por imagen de origen y no por sesión.** Ver la sección 1.
4. **Entorno congelado con `uv.lock`** en lugar de una imagen Docker. Cada registro guarda las versiones, la revisión de Git y la huella del lockfile.

## 6. Comparación con las referencias publicadas

Solo PatchCore tiene, por ahora, valores por categoría verificados en el artículo original: tablas suplementarias S1–S3 de [arXiv 2106.08265](https://arxiv.org/abs/2106.08265), WideResNet-50, *coreset* del 10 %.

| Métrica (*bottle*) | Publicado (PatchCore-10) | Medido (`f226cc71`) | Diferencia |
| --- | ---: | ---: | ---: |
| I-AUROC | 100 | 100,0 | 0,0 pp |
| P-AUROC | 98,6 | 98,5 | −0,1 pp |
| PRO | 96,1 | 94,4 | −1,7 pp |

La reproducción de PatchCore cumple el criterio de dos puntos porcentuales. El PRO medido usa el límite de FPR 0,30 y un 10 % menos de normales, así que una diferencia de 1,7 puntos es compatible con ese cambio.

Para EfficientAD-S, DRAEM y Dinomaly no se pudieron leer las tablas por categoría. Los anexos de EfficientAD y Dinomaly no aparecen en las versiones de arXiv consultadas, y la página de DRAEM no respondió. Deben completarse desde los PDF o los materiales suplementarios antes de cerrar E0. Como referencia agregada, Dinomaly ViT-Base reporta en MVTec AD completo un I-AUROC de 99,6 y un AU-PRO de 94,8 (Tabla 1 de [arXiv 2405.14325](https://arxiv.org/abs/2405.14325)). Ese promedio de todas las categorías no sirve para aceptar la reproducción de *bottle*.

## 7. Pendientes

- **E7, robustez.** El cuaderno agrupa por `group_id`, que aquí es una imagen, así que `robustness.csv` no aporta un desglose útil. Hay que rehacerlo agrupando por fecha de captura.
- **Revisar la galería de errores.** Está en `artifacts/final/<hash>/<run>/error-*.png`, en la estación. Hay que revisarla para explicar la baja localización.
- **Analizar las diferencias pareadas entre modelos.** El protocolo pide un *bootstrap* pareado por pieza para comparar modelos. El repositorio todavía no lo implementa.
- **E2–E5.** Escasez de normales, calidad y aporte de sintéticos, y aumento de datos.
