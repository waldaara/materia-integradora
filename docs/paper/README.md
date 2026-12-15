# Paper IEEE

Proyecto LaTeX autocontenido, escrito en inglés: `paper.tex` (plantilla IEEE *conference* con IEEEtran). Las referencias y la figura, dibujada con `pgfplots`, están dentro del mismo archivo. Si se añaden imágenes, van en `figures/`.

El texto resume el estudio con los resultados publicados en `results/` y el [informe de diciembre](../reports/2026-12-baseline-results.md): las 30 corridas de E1 y E8, el solapamiento Dice e IoU y el diagnóstico de PatchCore por ventanas. Los experimentos con pares sintéticos externos aún no tienen resultados y solo aparecen como trabajo futuro.

El formato sigue la guía oficial [IEEEtran HOWTO](../context/ieeetran-howto.pdf). No se modifican márgenes, fuentes ni la clase.

Para compilar, comprime esta carpeta y súbela a Overleaf (New Project → Upload Project). Compila con pdfLaTeX sin cambios.

```bash
cd docs/paper && zip -r ../../paper.zip . -x README.md
```
