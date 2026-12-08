# TP3 – Procesamiento de Imágenes I (TUIA – UNR, 2026)

Resolución del Trabajo Práctico N° 3: **Detección de carril** (`deteccion_carril.py`).

El informe, con el análisis y los resultados, está en [`informe/Informe_TP3_PDI.pdf`](informe/Informe_TP3_PDI.pdf).

## Integrantes

- Aguirre, Federico
- Gambandé, Sara
- Paladini, Fabrizio

## Requisitos

| Software | Versión |
|---|---|
| Python | 3.14.7 |
| opencv-python | 5.1.0 |
| numpy | 2.5.5 |
| matplotlib | 3.11.2 |

```bash
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows
.venv\Scripts\activate

pip install opencv-python==5.1.0.95 numpy==2.5.5 matplotlib==3.11.2
```

## Videos de entrada

Copiar los videos provistos por la cátedra en la carpeta `videos/` con estos nombres: `ruta_1.mp4` y `ruta_2.mp4`.

## Ejecución

```bash
python deteccion_carril.py
```

Por cada video:

1. Muestra una figura con las etapas del procesamiento del primer frame (ROI, grises, histograma con el umbral de Otsu, pintura segmentada, bordes de Canny y segmentos de Hough) y otra con el carril detectado. Hay que cerrar cada ventana para que siga. Las figuras se guardan en `informe_figuras/`.
2. Reproduce el video con las líneas del carril en azul (tecla `q` para cortar) y lo guarda en `salida/<video>_carril.mp4`.
3. Imprime la cantidad de frames, el rango del umbral de Otsu calculado y cuántos frames no tuvieron detección.

Para no abrir ventanas, poner `MOSTRAR = False` al principio del script (las figuras y los videos se guardan igual).
