# materia-integradora

## Documentación del proyecto

Guarda los documentos en PDF o Markdown según su propósito.

- [Contexto](docs/context/). La propuesta de tesis describe el problema, los objetivos y el alcance del estudio. El protocolo define cómo seleccionar y evaluar las arquitecturas. La guía IEEEtran HOWTO fija el formato del paper.
- [Informes](docs/reports/). Aquí se registran avances y resultados parciales, como el recuento de imágenes revisadas y los tipos de anomalías encontrados en las tapas. El [informe de diciembre de 2026](docs/reports/2026-12-baseline-results.md) reúne las 30 corridas finales de E1 y E8, la referencia pública, el costo, los errores por fecha, el solapamiento Dice e IoU de los segmentadores y el diagnóstico de PatchCore por ventanas. El [informe de variantes](docs/reports/2026-12-scarcity-and-training-results.md) reúne la escasez de normales, el aumento, las mejoras de entrenamiento y los pares sintéticos. El [paper](docs/paper/paper.tex) resume el estudio en formato IEEE. La [tesis](docs/thesis/thesis.tex) desarrolla el estudio completo en cuatro capítulos.

## Reproducir los experimentos

El estudio compara PatchCore, EfficientAD-S, DRAEM y Dinomaly para detectar y localizar defectos en tapas industriales. El flujo comienza con una prueba corta de cada arquitectura en MVTec AD. Después se congelan los modelos y se evalúan sobre las mismas tapas reales. Como línea base de comparación, E8 añade SuperSimpleNet sin y con supervisión y cuatro segmentadores supervisados (U-Net, DeepLabV3+, SegFormer y UPerNet) que aprenden también de las tapas defectuosas.

1. [Preparar el equipo Windows](docs/guides/windows-setup.md). Instalar con `uv`, configurar Roboflow y verificar CUDA.
2. [Preparar los datos](docs/guides/dataset.md). Reutilizar la v4 congelada y consultar las limitaciones por fecha de captura.
3. [Ejecutar el protocolo](docs/guides/experiments.md). Abrir los cuadernos en orden, estimar el tiempo con la GPU real e interpretar las métricas.

| Ruta | Contenido |
| --- | --- |
| `configs/models/` | Configuración versionada de cada arquitectura |
| `notebooks/data/` | Descarga, auditoría y congelamiento |
| `notebooks/models/` | Un punto de entrada por arquitectura |
| `notebooks/shared/` | Código Python común a los cuadernos |
| `notebooks/evaluation/` | TEST, estadísticas, ejemplos de errores y ablaciones |
| `data/` | Exportaciones, máscaras, datos públicos y pares sintéticos locales |
| `artifacts/` | Pesos, registros, predicciones, imágenes de errores y tablas locales |
| `docs/reports/` | Informes en español seleccionados para compartir |
| `docs/thesis/` | Tesis en LaTeX, lista para comprimir y subir a Overleaf |
| `docs/paper/` | Paper IEEE en LaTeX, lista para comprimir y subir a Overleaf |
| `apps/api/` | API de la demo: carga los diez modelos y las seis variantes de E9 y ejecuta la inferencia |
| `apps/web/` | Página de la demo: inspección de una imagen, resultados, análisis y mejoras del estudio |

Los cuadernos crean los directorios de trabajo cuando los necesitan. Los datos privados, las credenciales y las salidas voluminosas quedan fuera de Git.

## Demo web

La [demo](docs/guides/demo.md) sube una foto de una tapa y muestra, para cada uno de los diez modelos (cinco no supervisados y cinco supervisados), si es defectuosa y dónde está la anomalía. Aparte muestra las seis variantes de E9, marcadas como no confirmadas. También presenta los resultados de TEST, los análisis de solapamiento, contrastes pareados, fechas de captura y ventanas de PatchCore, y los experimentos posteriores E2, E4, E5 y E9. Se ejecuta en la estación con GPU, donde están los pesos, y se abre desde otro equipo con un túnel SSH.

Los [resultados compartidos](results/README.md) reúnen el registro de cada corrida y las métricas finales que se pueden consultar desde GitHub.
