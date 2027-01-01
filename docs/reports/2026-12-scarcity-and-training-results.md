# Escasez, aumento, mejoras de entrenamiento y sintéticas (E2, E5, E9 y E4)

Resultados al 1 de enero de 2027 sobre la versión 4 del conjunto, con las particiones originales de 648, 113 y 87 imágenes. Las líneas base son las corridas congeladas de E1 y E8 descritas en el [informe de diciembre](2026-12-baseline-results.md). Los planes, las métricas por corrida y las diferencias pareadas están en [`scarcity`](../../results/studies/b69ff276d5771cb182e7a048a30fc6034ade77a58f86bdbb2d731729b32605be/scarcity), [`augmentation`](../../results/studies/b69ff276d5771cb182e7a048a30fc6034ade77a58f86bdbb2d731729b32605be/augmentation) y [`training`](../../results/studies/b69ff276d5771cb182e7a048a30fc6034ade77a58f86bdbb2d731729b32605be/training).

Salvo indicación contraria, cada valor es la media ± desviación estándar de tres semillas en TEST. Los corchetes contienen el intervalo t del 95 % de la diferencia pareada por semilla. Con tres semillas esos intervalos son anchos, describen la variación entre entrenamientos y no la incertidumbre de muestreo de las tapas. No se corrigieron por comparaciones múltiples.

## 1. Procedimiento

1. Las 73 corridas nuevas (36 de E2, 12 de E5 y 25 de E9) terminaron en estado PASS. Un intento adicional de UPerNet con lote 8 casi llenó la memoria de la GPU y se detuvo tras más de cinco horas sin terminar. Se sustituyó por la variante con lote 4. Las 12 corridas de E4 también terminaron en estado PASS.
2. Las variantes de E9 se eligieron en VAL. La selección está en la [guía de experimentos](../guides/experiments.md#selección-de-las-variantes-de-entrenamiento-e9).
3. Antes de medir cada bloque se congelaron las huellas de pesos, registros y umbrales. TEST se evaluó una vez por corrida.
4. **TEST ya se había observado en E1 y E8.** E9 se diseñó después, de modo que es una comparación posterior y no una confirmación independiente.

## 2. E2: menos normales de entrenamiento

Subconjuntos anidados del 10, 25, 50 y 100 % de las 85 normales de TRAIN (8, 21, 42 y 85 imágenes), con el mismo número de pasos en los modelos que se entrenan por gradiente.

| Modelo | Métrica | 10 % | 25 % | 50 % | 100 % (E1) |
| --- | --- | ---: | ---: | ---: | ---: |
| Dinomaly | I-AUROC | 0,990 ± 0,003 | 0,996 ± 0,003 | 0,999 ± 0,001 | 0,997 ± 0,001 |
| | AU-PRO | 0,233 ± 0,014 | 0,255 ± 0,006 | 0,269 ± 0,005 | 0,283 ± 0,005 |
| EfficientAD-S | I-AUROC | 0,992 ± 0,003 | 0,993 ± 0,003 | 0,997 ± 0,000 | 0,996 ± 0,002 |
| | AU-PRO | 0,342 ± 0,025 | 0,359 ± 0,018 | 0,319 ± 0,027 | 0,336 ± 0,028 |
| PatchCore | I-AUROC | 0,968 ± 0,007 | 0,974 ± 0,006 | 0,978 ± 0,002 | 0,987 ± 0,003 |
| | AU-PRO | 0,255 ± 0,029 | 0,234 ± 0,010 | 0,208 ± 0,019 | 0,194 ± 0,006 |
| DRAEM-Ref | I-AUROC | 0,963 ± 0,021 | 0,922 ± 0,094 | 0,989 ± 0,011 | 0,959 ± 0,027 |
| | AU-PRO | 0,234 ± 0,046 | 0,267 ± 0,036 | 0,252 ± 0,101 | 0,356 ± 0,137 |

![I-AUROC y AU-PRO según la fracción de normales](../../results/studies/b69ff276d5771cb182e7a048a30fc6034ade77a58f86bdbb2d731729b32605be/scarcity/curve.png)

- **H3 no se apoya.** En el ANOVA de arquitectura por fracción sobre el I-AUROC, la interacción no es significativa: F(9, 32) = 0,87 y p = 0,56. Tampoco lo es sobre rangos (p = 0,26). El efecto de la arquitectura sí lo es (F(3, 32) = 5,77; p = 0,003) y el de la fracción no (p = 0,29). Las tablas y el cálculo están en [`anova.csv`](../../results/studies/b69ff276d5771cb182e7a048a30fc6034ade77a58f86bdbb2d731729b32605be/scarcity/anova.csv) y el [cuaderno](../../notebooks/evaluation/09-scarcity.ipynb).
- **No apoyar H3 no demuestra que el efecto sea igual en todas.** DRAEM aporta casi toda la varianza residual y con tres semillas la potencia es baja. La escala también está cerca de su techo.
- **La detección cae poco.** Con ocho normales, el I-AUROC de PatchCore baja 0,019 [−0,030; −0,007] y el de Dinomaly 0,007 [−0,014; −0,001]. En EfficientAD-S y DRAEM el intervalo incluye el cero.
- **La decisión de PatchCore sí empeora.** Con el 10 % rechaza 27 de 36 normales acumuladas en las tres semillas, frente a 12 con todas.
- **La localización no sigue una sola dirección.** Dinomaly pierde AU-PRO al 10 % (−0,050 [−0,074; −0,027]). PatchCore lo gana al 25 % (+0,040 [+0,026; +0,055]), un comportamiento que este diseño no explica.

## 3. E5: reflexión horizontal

| Modelo | I-AUROC sin → con | Diferencia | AU-PRO sin → con | Diferencia |
| --- | ---: | ---: | ---: | ---: |
| Dinomaly | 0,997 → 0,997 | 0,000 [0,000; 0,000] | 0,283 → 0,289 | +0,006 [−0,004; +0,016] |
| EfficientAD-S | 0,996 → 0,998 | +0,002 [−0,005; +0,009] | 0,336 → 0,310 | −0,026 [−0,095; +0,044] |
| PatchCore | 0,987 → 0,986 | −0,001 [−0,011; +0,009] | 0,194 → 0,193 | −0,001 [−0,017; +0,016] |
| DRAEM-Ref | 0,959 → 0,994 | +0,036 [−0,025; +0,096] | 0,356 → 0,211 | −0,145 [−0,557; +0,268] |

Ninguna diferencia en las métricas primarias es concluyente. DRAEM-Ref rechaza 15 normales acumuladas en lugar de 30, pero su AU-PRO medio baja. No hay motivo para añadir la reflexión a los modelos entrenados solo con normales.

## 4. E9: resolución y aumento sin cambiar la arquitectura

| Modelo y variante | P-AP | AU-PRO | Diferencia de AU-PRO | Dice con corte de VAL | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| U-Net, 768 px, lote 4 y aumento | 0,482 → 0,664 | 0,821 → 0,912 | +0,091 [+0,041; +0,141] | 0,483 → 0,585 | 0,972 → 0,978 |
| UPerNet, 512 px, lote 4 y aumento | 0,493 → 0,615 | 0,760 → 0,911 | +0,151 [+0,030; +0,273] | 0,462 → 0,568 | 0,974 → 0,996 |
| SegFormer, 512 px y aumento | 0,511 → 0,627 | 0,798 → 0,905 | +0,107 [+0,079; +0,136] | 0,476 → 0,566 | 0,989 → 0,998 |
| DeepLabV3+, 512 px y aumento | 0,508 → 0,591 | 0,810 → 0,879 | +0,069 [−0,011; +0,149] | 0,461 → 0,560 | 0,963 → 0,993 |
| Dinomaly, 672 px con recorte de 588 | 0,113 → 0,145 | 0,283 → 0,421 | +0,138 [+0,093; +0,184] | | 0,985 → 0,987 |
| PatchCore, 512 px | 0,053 → 0,105 | 0,194 → 0,362 | +0,169 [+0,157; +0,181] | | 0,970 → 0,947 |

- **La localización media mejora en los seis modelos.** El intervalo del AU-PRO queda sobre cero en cinco. En DeepLabV3+ incluye el cero, aunque el de Dice no (+0,099 [+0,070; +0,128]).
- **La detección por imagen no cambia de forma concluyente.** El intervalo del I-AUROC incluye el cero en los seis casos.
- **PatchCore localiza mejor y decide peor.** Rechaza 25 normales acumuladas frente a 12 de la línea base, y su F1 baja.
- **U-Net cambia el tipo de error.** Pasa de 13 falsos positivos y ningún falso negativo a 4 y 6. Para la inspección, dejar pasar un defecto puede costar más que rechazar una tapa buena.
- **SegFormer y UPerNet ofrecen el mejor equilibrio observado.** SegFormer acumula 0 falsos positivos y 1 falso negativo. UPerNet acumula 2 y 0.
- **El ajuste cuesta más.** U-Net pasa de 5 a 46 minutos por semilla, SegFormer de 10 a 55 y UPerNet de 14 a 68. Algunas corridas compartieron la GPU, así que son tiempos aproximados.

La resolución, el aumento y, en U-Net y UPerNet, el tamaño de lote cambian a la vez. Los resultados evalúan la receta completa y no cada componente. La exploración de una semilla en VAL orienta sobre ellos, pero no los separa.

## 5. E4: pares sintéticos en U-Net y SegFormer

Las seis corridas añaden los 360 pares sintéticos revisados a las 648 imágenes reales y conservan las 4 050 actualizaciones de E8. El 35,7 % del conjunto de entrenamiento es sintético. El plan, las métricas y las diferencias están en [`supervision/synthetic`](../../results/studies/b69ff276d5771cb182e7a048a30fc6034ade77a58f86bdbb2d731729b32605be/supervision/synthetic/f7c0468b9873).

| Modelo | Métrica | Solo reales (E8) | Con pares | Diferencia |
| --- | --- | ---: | ---: | ---: |
| U-Net | I-AUROC | 0,994 ± 0,003 | 0,990 ± 0,009 | −0,004 [−0,029; +0,020] |
| | P-AP | 0,482 ± 0,027 | 0,518 ± 0,007 | +0,037 [−0,037; +0,110] |
| | AU-PRO | 0,821 ± 0,019 | 0,822 ± 0,028 | +0,001 [−0,093; +0,094] |
| | F1 | 0,972 ± 0,020 | 0,993 ± 0,000 | +0,021 [−0,029; +0,071] |
| SegFormer | I-AUROC | 0,983 ± 0,028 | 0,988 ± 0,008 | +0,006 [−0,051; +0,063] |
| | P-AP | 0,511 ± 0,006 | 0,526 ± 0,007 | +0,015 [+0,010; +0,020] |
| | AU-PRO | 0,798 ± 0,016 | 0,800 ± 0,011 | +0,002 [−0,067; +0,071] |
| | F1 | 0,989 ± 0,010 | 0,983 ± 0,004 | −0,006 [−0,039; +0,026] |

- **El AU-PRO no cambia.** Las diferencias medias son de 0,002 o menos y sus intervalos incluyen el cero.
- **La P-AP sube un poco.** Aumenta en las seis comparaciones por semilla, pero el intervalo solo excluye el cero en SegFormer, con una ganancia pequeña.
- **Los errores cambian en sentidos opuestos.** U-Net pasa de 13 a 3 falsos positivos acumulados y sigue sin falsos negativos. SegFormer pasa de 4 a 8 falsos positivos y de 1 a 0 falsos negativos.
- **La ganancia de E9 es mayor.** Con las 648 imágenes reales, aumentar la resolución y las transformaciones sube el AU-PRO medio en 0,091 y 0,107.
- **Las latencias de estas corridas no son comparables.** Se midieron mientras otros entrenamientos usaban la GPU.

La primera ejecución de la evaluación se detuvo antes de procesar TEST, porque la ruta de salida superaba el límite de Windows. Se acortó el nombre de la carpeta y se conservó el plan congelado.

## 6. E4: pares sintéticos en DRAEM e hipótesis H2

DRAEM-Proyecto sustituye la síntesis interna por los 360 pares. La variante mixta reparte las anomalías entre ambas fuentes. Las dos conservan las semillas 17, 43 y 61, los 59 500 pasos y la proporción de anomalías de DRAEM-Ref. El plan, las métricas y las diferencias están en [`synthetic`](../../results/studies/b69ff276d5771cb182e7a048a30fc6034ade77a58f86bdbb2d731729b32605be/synthetic/f7c0468b9873).

| Variante | Métrica | DRAEM-Ref (E1) | Con pares | Diferencia |
| --- | --- | ---: | ---: | ---: |
| DRAEM-Proyecto | I-AUROC | 0,959 ± 0,027 | 0,921 ± 0,078 | −0,038 [−0,191; +0,114] |
| | P-AP | 0,032 ± 0,014 | 0,022 ± 0,006 | −0,010 [−0,053; +0,032] |
| | AU-PRO | 0,356 ± 0,137 | 0,229 ± 0,028 | −0,126 [−0,459; +0,206] |
| | F1 | 0,938 ± 0,016 | 0,939 ± 0,015 | +0,002 [−0,007; +0,011] |
| DRAEM mixta | I-AUROC | 0,959 ± 0,027 | 0,857 ± 0,202 | −0,101 [−0,670; +0,467] |
| | P-AP | 0,032 ± 0,014 | 0,100 ± 0,114 | +0,068 [−0,247; +0,383] |
| | AU-PRO | 0,356 ± 0,137 | 0,350 ± 0,077 | −0,006 [−0,364; +0,353] |
| | F1 | 0,938 ± 0,016 | 0,936 ± 0,017 | −0,002 [−0,010; +0,006] |

- **H2 no se apoya.** El criterio exigía un intervalo positivo para el AU-PRO de DRAEM-Proyecto menos DRAEM-Ref. La diferencia fue negativa en las tres semillas (−0,048, −0,281 y −0,050) y su intervalo incluye el cero. No hay evidencia de mejora y tampoco se demuestra un deterioro.
- **La variante mixta es inestable.** Con la semilla 43 el I-AUROC bajó a 0,624. Con la 17 la P-AP subió a 0,231. Una sola semilla habría llevado a conclusiones opuestas.
- **El umbral sigue siendo poco útil.** DRAEM-Proyecto acumula 28 falsos positivos de 36 y la mixta 30, frente a 30 de DRAEM-Ref. Cada variante suma un falso negativo.
- **El contraste tiene poca potencia.** Con tres semillas y la variación de DRAEM-Ref, solo se habrían detectado diferencias grandes.
- **El efecto de las tapas base no se puede separar.** Los 360 pares usan bases sintéticas, así que el resultado describe el conjunto completo.

## 7. Pendiente

Los seis modelos mejorados en E9 necesitan una captura nueva para una confirmación independiente.
