# TP3 PDI - Deteccion de carril

Integrantes: Aguirre Federico, Gambandé Sara, Paladini Fabrizio

El informe esta en `informe/Informe_TP3_PDI.pdf`.

## Versiones

| Software | Version |
|---|---|
| Python | 3.14.2 |
| opencv-python | 5.1.0.95 |
| numpy | 2.5.2 |
| matplotlib | 3.11.1 |

```bash
pip install opencv-python==5.1.0.95 numpy==2.5.2 matplotlib==3.11.1
```

## Videos de entrada

Descargar `ruta_1.mp4` y `ruta_2.mp4` de https://drive.google.com/drive/folders/1pU8LP5n8e4wbVIbQliKi53fh7-WUQvMS?usp=sharing y ponerlos en la carpeta `videos/`.

## Ejecucion

Hay que ejecutarlo desde la carpeta del TP:

```bash
python deteccion_carril.py
```

Para cada video:

1. Muestra una figura con las etapas del primer frame (ROI, grises, histograma con el umbral de Otsu, umbralado, lineas de Hough y carril detectado) e imprime el umbral de Otsu. Hay que cerrar la figura para que siga.
2. Reproduce el video con el carril en azul (con `q` se corta) y lo guarda en `salida/<video>_carril.mp4`.
3. Al terminar imprime un resumen: cantidad de frames, rango del umbral de Otsu y frames sin deteccion.
