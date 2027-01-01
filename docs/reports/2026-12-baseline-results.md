# Detección y localización de defectos en tapas de hojalata

Informe de avance del 15 de diciembre de 2026. Resume las corridas ejecutadas entre el 1 y el 9 de diciembre y los dos análisis posteriores del 15 de diciembre, que reutilizan los pesos y mapas congelados sin reentrenar en la estación Windows (RTX 2080 Ti de 11 GB, controlador 610.88, Python 3.11.18, PyTorch 2.6.0+cu124, Anomalib 2.6.2, Lightning 2.6.6). Los registros completos están en [`results/runs/`](../../results/runs/) y las tablas del estudio en [`results/studies/b69ff276…/`](../../results/studies/b69ff276d5771cb182e7a048a30fc6034ade77a58f86bdbb2d731729b32605be/).

**Resultado principal.** Las cuatro arquitecturas originales separan bien las imágenes por riesgo, pero la mejor P-AP entre ellas es 0,113. Con máscaras de entrenamiento, SegFormer llegó a 0,511 y U-Net obtuvo el mayor AU-PRO (0,821). La extensión E8 ya tiene las 18 evaluaciones finales, además de las 12 de E1. Ninguna contiene pares sintéticos externos. Con corte fijo 0,5, los cuatro segmentadores quedan en Dice de 0,477 a 0,492 sin diferencias claras entre ellos. Dividir la imagen en ventanas empeoró la localización de PatchCore en VAL en las tres semillas.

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

E1 usa las 85 normales de TRAIN. En E8, cinco configuraciones usan las 648 imágenes y sus máscaras, y SuperSimpleNet sin supervisión usa las mismas 85 normales. VAL fija cada umbral de imagen. Ambos planes se evaluaron en el mismo TEST.

### Decisiones y limitaciones de la partición

- **Se conservó la división de Roboflow.** Es la fuente de verdad del proyecto y no se volvió a dividir.
- **Un grupo por imagen de origen.** El campo `group_id` toma el nombre de la captura antes del sufijo `.rf.` de Roboflow. Ninguna captura de origen aparece en dos particiones.
- **Las sesiones de captura se reparten entre particiones.** El nombre de cada archivo trae la fecha de captura. La sesión del 12/07/2024 aparece en TRAIN, VAL y TEST con fotos tomadas a minutos de distancia. Esto no cumple la regla del protocolo de agrupar por sesión y debe declararse como amenaza a la validez interna: los resultados pueden ser optimistas frente a una sesión nueva.
- **Las normales de VAL y TEST vienen todas de la sesión del 12/07/2024.** TRAIN tiene 73 normales de esa fecha y 12 del 17/06/2024.
- **TEST tiene solo 12 normales.** Una diferencia de pocas milésimas en I-AUROC equivale a reordenar una o dos imágenes y no debe interpretarse como ventaja.
- **La etiqueta normal es "sin anotación de defecto".** Se derivó de las anotaciones de Roboflow. Hubo una revisión cruzada entre compañeros de aproximadamente 400 imágenes defectuosas y 100 normales, pero no una doble anotación independiente, así que no hay un índice de acuerdo entre anotadores.

| Fecha de captura | TRAIN normal | TRAIN defecto | VAL normal | VAL defecto | TEST normal | TEST defecto |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 21/05/2024 | 0 | 46 | 0 | 0 | 0 | 36 |
| 17/06/2024 | 12 | 131 | 0 | 0 | 0 | 9 |
| 12/07/2024 | 73 | 386 | 15 | 98 | 12 | 30 |

## 2. E0: factibilidad y referencia pública

Los cuatro modelos aprobaron el preflight. Los picos medidos durante los ajustes finales se detallan en la sección 4.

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
- **Localización por píxel.** Es débil en todas las arquitecturas: P-AP de 0,03 a 0,11 y AU-PRO de 0,19 a 0,36. Los modelos detectan la tapa defectuosa, pero sus mapas coinciden poco con las máscaras anotadas. En el benchmark público los mismos modelos alcanzan AU-PRO de 0,82 a 0,97, pero el cambio de dominio y las diferencias de implementación aún no se pueden separar. Hipótesis pendientes de revisar con la galería de errores: defectos pequeños frente a la resolución de entrada (256 o 392 px), máscaras con más detalle del que el modelo resuelve, o normales con variación propia que los mapas marcan como anómala.
- **Las 75 imágenes defectuosas conservaron al menos un píxel de defecto** (`outside_roi = 0` en todas las corridas). Esto no descarta recortes parciales. Las 1 496 regiones conexas pueden incluir fragmentos de una misma falla.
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

## 6. Alcance de la comparación con los artículos

Valores en porcentaje. Cada celda indica **publicado → local**. Se usan las corridas de la sección 2, incluida la segunda de DRAEM. El criterio de concordancia es una distancia de hasta dos puntos porcentuales en condiciones equivalentes.

| Referencia | I-AUROC | P-AUROC | P-AP | AU-PRO | Lectura |
| --- | ---: | ---: | ---: | ---: | --- |
| [PatchCore-10, tablas S1–S3](https://arxiv.org/pdf/2106.08265) | 100 → 100 | 98,6 → 98,55 | — → 77,0 | 96,1 → 94,44 | Dentro del margen en las tres métricas contrastadas. |
| [DRAEM, tablas 1 y 2](https://arxiv.org/pdf/2108.07610) | 99,2 → 94,44 | 99,1 → 92,77 | 86,5 → 49,46 | — → 81,8 | Fuera del margen. La diferencia en P-AP es de −37,04 puntos. |
| [Dinomaly, suplemento A14 y A15](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Guo_Dinomaly_The_Less_CVPR_2025_supplemental.pdf) | 100 → 100 | 99,2 → 99,08 | 88,6 → 86,59 | 96,6 → 96,82 | El artículo entrena con varias categorías y aquí solo se usó una. |
| [EfficientAD-S, tablas 10 y 12](https://arxiv.org/pdf/2303.14535) | — → 100 | — → 98,49 | — → 82,77 | — → 94,96 | Las tablas reportan 98,8 de I-AUROC y 93,1 de AU-PRO en MVTec AD agregado. |

El guion indica que no se cotejó un valor por categoría para esa métrica. No se usó el promedio de MVTec AD como si fuera *bottle*. E0 acredita que los métodos se ejecutaron. Antes de repetir DRAEM conviene revisar las texturas, la síntesis interna, las transformaciones de máscaras, el cálculo de la puntuación y la proporción de normales reservada. Una nueva corrida de referencia se registra por separado.

## 7. E8 ya evaluado en TEST

Las [18 corridas](../../results/studies/b69ff276d5771cb182e7a048a30fc6034ade77a58f86bdbb2d731729b32605be/supervision/runs.csv) y su [resumen](../../results/studies/b69ff276d5771cb182e7a048a30fc6034ade77a58f86bdbb2d731729b32605be/supervision/summary.csv) usan semillas 17, 29 y 43. La tabla muestra media ± desviación estándar, medias de las latencias por corrida en milisegundos, memoria máxima reservada media y tiempo de ajuste medio por semilla.

| Configuración | I-AUROC | F1 | P-AUROC | P-AP | AU-PRO | p50 / p95 | GiB | s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| U-Net | 0,994 ± 0,003 | 0,972 ± 0,020 | 0,933 ± 0,005 | 0,482 ± 0,027 | 0,821 ± 0,019 | 26,8 / 35,8 | 1,40 | 298 |
| SegFormer | 0,983 ± 0,028 | 0,989 ± 0,010 | 0,940 ± 0,004 | 0,511 ± 0,006 | 0,798 ± 0,016 | 41,3 / 43,5 | 2,10 | 582 |
| DeepLabV3+ | 0,992 ± 0,002 | 0,963 ± 0,004 | 0,939 ± 0,004 | 0,508 ± 0,002 | 0,810 ± 0,004 | 34,9 / 35,4 | 1,73 | 371 |
| UPerNet | 0,983 ± 0,015 | 0,974 ± 0,013 | 0,907 ± 0,005 | 0,493 ± 0,013 | 0,760 ± 0,056 | 26,8 / 54,9 | 3,30 | 832 |
| SuperSimpleNet normal | 0,998 ± 0,001 | 0,985 ± 0,004 | 0,755 ± 0,003 | 0,065 ± 0,003 | 0,299 ± 0,012 | 44,9 / 48,0 | 5,65 | 1734 |
| SuperSimpleNet supervisado | 1,000 ± 0,000 | 0,998 ± 0,004 | 0,941 ± 0,002 | 0,316 ± 0,003 | 0,643 ± 0,008 | 44,6 / 47,1 | 5,65 | 7378 |

**Comparación principal.** U-Net con ResNet-34 alcanza el mayor AU-PRO. SegFormer con MiT-B2 alcanza la mayor P-AP. Frente a los mejores promedios respectivos de E1, las diferencias son +0,465 y +0,398. Son comparaciones entre configuraciones que acceden a distinta información. DeepLabV3+ y UPerNet son referencias adicionales. Los cuatro segmentadores usaron ImageNet, 256 × 256, FP32, lote 8, 50 épocas, 4 050 pasos, AdamW, tasa y decaimiento de 0,0001, BCE + Dice y el estado final sin aumento. Se tomó el máximo del mapa para la decisión de imagen. U-Net varió entre 7,11 y 40,95 ms de p50, por lo que conviene repetir el cronometraje antes de elegir por velocidad.

**Comparación dentro de SuperSimpleNet.** La P-AP subió de 0,065 a 0,316 y el AU-PRO de 0,299 a 0,643. Las dos variantes usaron Wide ResNet-50-2, capas 2 y 3, 256 × 256, lote 8 y 300 épocas. Al usar las defectuosas, el ajuste pasó de 3 300 a 24 300 pasos. Cambiaron la información y el presupuesto efectivo. Para aislar la supervisión se necesitaría igualar también los pasos.

**Evaluación común.** Los mapas se proyectaron con interpolación bilineal y las máscaras originales con vecino más cercano al centro de 392 × 392 sobre 448 × 448. Se usaron 65 536 niveles, ocho vecinos y FPR máxima de 0,30 para AU-PRO. Dice e IoU de las predicciones binarias no se pueden reconstruir a partir de estos promedios. El [cuaderno de solapamiento](../../notebooks/evaluation/06-overlap.ipynb) los calcula sobre los mapas de la estación a 0,5 fijo. Es un análisis posterior y no optimiza umbrales con TEST.

### Solapamiento a corte fijo

El [cuaderno](../../notebooks/evaluation/06-overlap.ipynb) suma los píxeles verdaderos positivos, falsos positivos y falsos negativos de las 87 imágenes de TEST, incluidas las 12 normales, en el campo común de 392 × 392. No aplica el veredicto por imagen. Las 12 corridas están en [`overlap.csv`](../../results/studies/b69ff276d5771cb182e7a048a30fc6034ade77a58f86bdbb2d731729b32605be/supervision/overlap.csv). Hay 179 083 píxeles de defecto en ese campo, el 1,34 % del total. La tabla añade la precisión y la exhaustividad por píxel, derivadas de los mismos conteos.

| Modelo | Dice | IoU | Precisión por píxel | Exhaustividad por píxel |
| --- | ---: | ---: | ---: | ---: |
| U-Net | 0,492 ± 0,013 | 0,327 ± 0,012 | 0,439 ± 0,036 | 0,564 ± 0,029 |
| SegFormer | 0,484 ± 0,002 | 0,319 ± 0,002 | 0,440 ± 0,008 | 0,537 ± 0,007 |
| DeepLabV3+ | 0,482 ± 0,004 | 0,318 ± 0,004 | 0,440 ± 0,002 | 0,534 ± 0,010 |
| UPerNet | 0,477 ± 0,022 | 0,313 ± 0,019 | 0,447 ± 0,090 | 0,535 ± 0,080 |

- **No hay un ganador.** La diferencia entre la media más alta y la más baja de Dice es 0,015. Es comparable a la desviación entre semillas de U-Net (0,013) y menor que la de UPerNet (0,022).
- **Los cuatro sobresegmentan.** Once de las doce corridas marcan más píxeles de los anotados. En promedio, con 0,5 algo menos de la mitad de los píxeles marcados son defecto y se recupera algo más de la mitad del área anotada.
- **UPerNet es el menos estable.** Con la semilla 17 marcó 151 334 píxeles y con la 29 marcó 307 158. Su Dice fue 0,492 y 0,452. Es coherente con su mayor desviación de AU-PRO (0,056).
- **El corte no se calibró.** Dice depende del umbral y 0,5 es la convención de la pérdida BCE. Elegirlo con TEST invalidaría la comparación. Un umbral por píxel debería fijarse en VAL.

## 8. Diagnóstico de escala de PatchCore en VAL

El [cuaderno de ventanas](../../notebooks/evaluation/07-patchcore-windows.ipynb) carga los tres pesos congelados de PatchCore y compara dos vistas de VAL. La vista completa redimensiona la imagen a 256 × 256, como en el ajuste. La vista por ventanas redimensiona a 448 × 448, la divide en cuatro ventanas de 256 × 256 con 64 píxeles de solapamiento por eje y promedia las puntuaciones en la intersección. Ambas se miden en el mismo campo común, con las 98 defectuosas y sus 1 341 regiones. La tabla está en [`patchcore-windows.csv`](../../results/studies/b69ff276d5771cb182e7a048a30fc6034ade77a58f86bdbb2d731729b32605be/validation/patchcore-windows.csv).

| Semilla | P-AUROC completa → ventanas | P-AP completa → ventanas | AU-PRO completa → ventanas |
| ---: | ---: | ---: | ---: |
| 17 | 0,739 → 0,583 | 0,069 → 0,041 | 0,281 → 0,224 |
| 29 | 0,740 → 0,582 | 0,069 → 0,041 | 0,281 → 0,224 |
| 43 | 0,739 → 0,582 | 0,069 → 0,041 | 0,284 → 0,223 |
| Media de la diferencia | −0,157 | −0,028 (−41 %) | −0,058 (−21 %) |

- **Las ventanas empeoran las tres métricas en las tres semillas.** El rango de las diferencias entre semillas es de 0,004 o menos. En PatchCore la semilla solo interviene en el submuestreo del banco, y las tres corridas dan mapas casi idénticos, así que las tres filas no son tres réplicas independientes.
- **La causa probable es el cambio de escala.** Cada ventana muestra la tapa 1,75 veces más grande que la imagen con la que se construyó el banco. Los parches dejan de parecerse a los normales almacenados y la puntuación sube también en zonas sin defecto. El cuaderno no aísla esta causa.
- **Qué descarta.** Este montaje no mejora la localización. No descarta el uso de ventanas con un banco construido a la misma escala, como el ensamble por ventanas de [Rolih et al.](https://openaccess.thecvf.com/content/CVPR2024W/VAND/html/Rolih_Divide_and_Conquer_High-Resolution_Industrial_Anomaly_Detection_via_Memory_Efficient_CVPRW_2024_paper.html). Esa variante requiere un ajuste nuevo y su comparación se haría en VAL.
- **VAL frente a TEST.** La vista completa en VAL (P-AUROC 0,739, AU-PRO 0,282) supera a la de TEST (0,704 y 0,194). El diagnóstico no usó TEST.

## 9. E7 por fecha y errores de decisión

El [cuaderno por fecha](../../notebooks/evaluation/05-capture-dates.ipynb) usa las decisiones de los planes ya publicados. Los desgloses de [E1](../../results/studies/b69ff276d5771cb182e7a048a30fc6034ade77a58f86bdbb2d731729b32605be/by-date.csv) y [E8](../../results/studies/b69ff276d5771cb182e7a048a30fc6034ade77a58f86bdbb2d731729b32605be/supervision/by-date.csv) conservan modelo, semilla y corrida. El 21 de mayo se detectaron las 36 defectuosas y el 17 de junio las nueve en cada corrida. La especificidad y el I-AUROC son indefinidos en ambas fechas. El 12 de julio concentra las 12 normales, 30 defectuosas y todos los errores. No se puede aislar el efecto de la fecha ni medir generalización a una sesión nueva.

| Modelo | Falsos positivos / 36 | Falsos negativos / 225 | Especificidad |
| --- | ---: | ---: | ---: |
| Dinomaly | 6 | 1 | 83,3 % |
| EfficientAD-S | 8 | 1 | 77,8 % |
| PatchCore | 12 | 2 | 66,7 % |
| DRAEM-Ref | 30 | 0 | 16,7 % |
| U-Net | 13 | 0 | 63,9 % |
| SegFormer | 4 | 1 | 88,9 % |
| DeepLabV3+ | 16 | 1 | 55,6 % |
| UPerNet | 9 | 3 | 75,0 % |
| SuperSimpleNet normal | 7 | 0 | 80,6 % |
| SuperSimpleNet supervisado | 0 | 1 | 100,0 % |

Se suman tres decisiones por foto. Siguen siendo 87 fotos. **DRAEM sí tiene F1 y AU-PRO** en [las tres filas de E1](../../results/studies/b69ff276d5771cb182e7a048a30fc6034ade77a58f86bdbb2d731729b32605be/runs.csv). Rechazó 7, 11 y 12 normales con las semillas 17, 43 y 61. La última declaró defectuosas las 87 tapas. Con esta prevalencia, rechazar todo da F1 = 150/162 = 0,926. Un I-AUROC alto describe el orden de las puntuaciones, sin garantizar que el umbral sea útil.

En el [análisis pareado](../../results/studies/b69ff276d5771cb182e7a048a30fc6034ade77a58f86bdbb2d731729b32605be/paired-rates.csv) se promedió el acierto por foto entre semillas y se remuestrearon las mismas imágenes para ambos modelos dentro de cada clase, con 10 000 réplicas y semilla 20261214. La diferencia de especificidad Dinomaly menos EfficientAD-S fue +5,6 puntos (intervalo percentil del 95 % de −22,3 a +36,1). Frente a DRAEM fue +66,7 puntos (+44,4 a +86,1). Estos intervalos exploratorios dependen de 12 normales y no cuantifican variación entre sesiones.

Para H1, el orden de E0 frente a E1 produjo τ-b de Kendall de 0,707 en I-AUROC y −0,333 en AU-PRO. Faltan intervalos pareados en las métricas primarias para aplicar el criterio original. H2 y H3 se contrastan en el [informe de E2, E5, E9 y E4](2026-12-scarcity-and-training-results.md). Ninguna de las dos se apoya.

## 10. Qué ejecutar a continuación

1. Conservar los dos planes originales. Los 30 registros finales tienen estado PASS y las huellas declaradas de registro y pesos coinciden con los planes. Los binarios completos y los logs de consola se verifican en la estación. El desglose por fecha, el solapamiento y el diagnóstico de ventanas ya se calcularon sin reentrenar.
2. Revisar en VAL la alineación de los polígonos y la pérdida de defectos pequeños al redimensionar. Las ventanas con el banco original empeoraron la localización (sección 8). Si se explora más resolución, construir el banco de normales a la misma escala de las ventanas y compararlo en VAL. No elegir la escala mirando TEST.
3. Auditar los pares externos derivados de capturas de TRAIN (hecho, ver [resultados de E4](2026-12-scarcity-and-training-results.md)). Comparar DRAEM-Proyecto con DRAEM-Ref y, por separado, U-Net y SegFormer con reales frente a reales más sintéticas. Mantener pasos, semillas y particiones. Registrar la fracción de pares y los deltas por semilla. Ver la [guía de ejecución](../guides/experiments.md).
4. En una captura futura, reservar una sesión completa con ambas clases e identificadores de pieza. La v4 permanece intacta. Como TEST ya se observó, las mejoras diseñadas después de este corte necesitan confirmación independiente.
