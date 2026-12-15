# Tesis (Proyecto Integrador ESPOL)

Proyecto LaTeX autocontenido: `thesis.tex` con todo el formato de la plantilla, más las imágenes que se añadan en `figures/`. Las referencias IEEE están dentro del mismo archivo.

Conserva en `thesis.tex` las instrucciones de la plantilla ESPOL como comentarios con `%` junto a cada sección. Al redactar una sección, activa solo su estructura y añade el texto definitivo. Mantén comentados los ejemplos, los campos sin completar y las páginas opcionales hasta que tengan contenido.

Para compilar, comprime esta carpeta y súbela a Overleaf (New Project → Upload Project). Compila con pdfLaTeX sin cambios.

```bash
cd docs/thesis && zip -r ../../thesis.zip . -x README.md
```
