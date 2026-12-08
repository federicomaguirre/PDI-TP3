# TP3 - Problema: Detección de carril
#   A. Detectar el carril por el que circula el auto, detectando las dos líneas que lo delimitan
#   B. Generar y guardar cada video con las líneas del carril resaltadas en azul
#
# Pipeline por frame:
#   1. ROI trapezoidal con cv2.fillPoly (AYUDA #2): solo la calzada delante del auto.
#   2. Escala de grises + umbral de Otsu calculado SOLO con los píxeles de la ROI (U3): separa la pintura
#      (clara) del asfalto (oscuro). El umbral se recalcula en cada frame: no hay umbral de intensidad fijo.
#   3. Bordes con Canny (U3).
#   4. Segmentos con la transformada de Hough probabilística cv2.HoughLinesP (U3, AYUDA #1).
#   5. Cada segmento se asigna a la línea izquierda o derecha según el signo de su pendiente y el lado de la
#      imagen en que está; con todos los segmentos de un lado se ajusta UNA recta (cuadrados mínimos).
#   6. Se dibujan las dos rectas en azul y se guarda el video.
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

CARPETA = os.path.dirname(os.path.abspath(__file__))
CARPETA_VIDEOS = os.path.join(CARPETA, 'videos')
CARPETA_SALIDA = os.path.join(CARPETA, 'salida')
CARPETA_FIGURAS = os.path.join(CARPETA, 'informe_figuras')
os.makedirs(CARPETA_SALIDA, exist_ok=True)
os.makedirs(CARPETA_FIGURAS, exist_ok=True)
VIDEOS = ['ruta_1', 'ruta_2']

# ROI: trapecio expresado como FRACCIÓN del ancho W y del alto H del frame. La cámara está fija dentro del auto,
# así que la calzada ocupa siempre la misma zona de la imagen. El borde superior queda un poco por debajo del
# punto de fuga (donde las líneas se juntan, ~0,55 H) y la base toma todo el ancho del carril.
ROI_Y_SUP = 0.60                # altura del borde superior del trapecio (fracción de H)
ROI_X_INF = (0.10, 0.95)        # extremos izquierdo y derecho de la base (fracción de W)
ROI_X_SUP = (0.46, 0.54)        # extremos izquierdo y derecho del borde superior (fracción de W)

# Canny: se aplica sobre la imagen BINARIA (0/255), donde el gradiente vale 0 o es máximo, así que los dos
# umbrales no influyen en el resultado. Se usan los valores del apunte de teoría (U3).
CANNY_T1, CANNY_T2 = 0.04 * 255, 0.1 * 255

# Hough probabilística: rho = 1 píxel y theta = 1 grado como en clase. Los otros tres parámetros están en
# FRACCIÓN de la altura de la ROI, para que no dependan de la resolución del video:
HOUGH_VOTOS = 0.10       # votos mínimos (puntos de borde alineados) para aceptar un segmento
HOUGH_LONG_MIN = 0.10    # longitud mínima de un segmento
HOUGH_GAP_MAX = 0.20     # hueco máximo para unir puntos en un mismo segmento (une los trazos de la línea discontinua)

AZUL = (255, 0, 0)       # OpenCV trabaja en BGR
GROSOR = 8

# Pon MOSTRAR = False para no abrir ventanas (las figuras y los videos se guardan igual).
MOSTRAR = True


def mostrar_figura(archivo):
    plt.tight_layout()
    plt.savefig(os.path.join(CARPETA_FIGURAS, archivo), dpi=110, bbox_inches='tight')
    if MOSTRAR:
        plt.show()
    else:
        plt.close()


def mascara_roi(H, W):
    """Máscara del trapecio de la calzada con cv2.fillPoly (AYUDA #2)."""
    y_sup = int(ROI_Y_SUP * H)
    vertices = np.array([[ROI_X_INF[0] * W, H - 1],
                         [ROI_X_SUP[0] * W, y_sup],
                         [ROI_X_SUP[1] * W, y_sup],
                         [ROI_X_INF[1] * W, H - 1]], dtype=np.int32)
    mascara = np.zeros((H, W), dtype=np.uint8)
    cv2.fillPoly(mascara, [vertices], 255)
    return mascara, vertices


def segmentar_pintura(frame, roi):
    """Escala de grises y umbral de Otsu calculado solo con los píxeles de la ROI (U3)."""
    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    T, _ = cv2.threshold(gris[roi > 0], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    binaria = np.uint8((gris > T) & (roi > 0)) * 255
    return gris, T, binaria


def detectar_segmentos(bordes, alto_roi):
    """Transformada de Hough probabilística (AYUDA #1). Devuelve una lista de (x1, y1, x2, y2)."""
    lineas = cv2.HoughLinesP(bordes, rho=1, theta=np.pi / 180,
                             threshold=int(HOUGH_VOTOS * alto_roi), lines=np.array([]),
                             minLineLength=int(HOUGH_LONG_MIN * alto_roi),
                             maxLineGap=int(HOUGH_GAP_MAX * alto_roi))
    if lineas is None:
        return []
    return [tuple(int(v) for v in l) for l in lineas.reshape(-1, 4)]


def separar_lados(segmentos, W):
    """En la imagen el eje y crece hacia abajo: la línea IZQUIERDA del carril sube hacia la derecha
    (pendiente negativa) y está en la mitad izquierda; la DERECHA tiene pendiente positiva y está en la
    mitad derecha. Lo que no cumple eso (segmentos horizontales, de otros carriles, etc.) se descarta."""
    izquierda, derecha = [], []
    for x1, y1, x2, y2 in segmentos:
        if x1 == x2:
            continue
        pendiente = (y2 - y1) / (x2 - x1)
        x_medio = (x1 + x2) / 2
        if pendiente < 0 and x_medio < W / 2:
            izquierda.append((x1, y1, x2, y2))
        elif pendiente > 0 and x_medio > W / 2:
            derecha.append((x1, y1, x2, y2))
    return izquierda, derecha


def ajustar_recta(segmentos):
    """Recta de cuadrados mínimos x = a*y + b que pasa por todos los extremos de los segmentos de un lado.
    Se escribe x en función de y porque después se dibuja entre dos alturas fijas (base del frame y borde
    superior de la ROI). Devuelve (a, b) o None si no hay segmentos."""
    if len(segmentos) == 0:
        return None
    xs = [x for x1, y1, x2, y2 in segmentos for x in (x1, x2)]
    ys = [y for x1, y1, x2, y2 in segmentos for y in (y1, y2)]
    a, b = np.polyfit(ys, xs, 1)
    return a, b


def dibujar_carril(frame, rectas, y_inf, y_sup):
    salida = frame.copy()
    for recta in rectas:
        if recta is None:
            continue
        a, b = recta
        cv2.line(salida, (int(a * y_inf + b), y_inf), (int(a * y_sup + b), y_sup), AZUL, GROSOR)
    return salida


def procesar_frame(frame, roi):
    """Pipeline completo de un frame. Devuelve las rectas y todos los pasos intermedios."""
    H, W = frame.shape[:2]
    alto_roi = H - int(ROI_Y_SUP * H)
    gris, T, binaria = segmentar_pintura(frame, roi)
    bordes = cv2.Canny(binaria, CANNY_T1, CANNY_T2)
    segmentos = detectar_segmentos(bordes, alto_roi)
    izquierda, derecha = separar_lados(segmentos, W)
    rectas = [ajustar_recta(izquierda), ajustar_recta(derecha)]
    return rectas, dict(gris=gris, T=T, binaria=binaria, bordes=bordes, segmentos=segmentos,
                        izquierda=izquierda, derecha=derecha)


def mostrar_etapas(nombre, frame, roi, vertices, rectas, pasos):
    """Figura con las etapas del procesamiento de un frame (para el informe)."""
    H = frame.shape[0]
    y_sup = int(ROI_Y_SUP * H)
    rgb = lambda img: cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    con_roi = frame.copy()
    cv2.polylines(con_roi, [vertices], isClosed=True, color=(0, 255, 0), thickness=3)

    con_segmentos = frame.copy()
    for x1, y1, x2, y2 in pasos['segmentos']:
        cv2.line(con_segmentos, (x1, y1), (x2, y2), (0, 0, 255), 2)        # rojo: descartados
    for x1, y1, x2, y2 in pasos['izquierda'] + pasos['derecha']:
        cv2.line(con_segmentos, (x1, y1), (x2, y2), (0, 255, 255), 3)      # amarillo: aceptados

    plt.figure(figsize=(15, 9))
    plt.suptitle(f'{nombre}: etapas del procesamiento (frame 0)')
    plt.subplot(231), plt.imshow(rgb(con_roi)), plt.title('1. Frame original + ROI (fillPoly)'), plt.axis('off')
    plt.subplot(232), plt.imshow(pasos['gris'] * (roi > 0), cmap='gray'), plt.title('2. Grises dentro de la ROI'), plt.axis('off')
    plt.subplot(233)
    plt.hist(pasos['gris'][roi > 0].ravel(), bins=256, range=(0, 256))
    plt.axvline(pasos['T'], color='r', label=f"Otsu T = {pasos['T']:.0f}")
    plt.yscale('log'), plt.legend(), plt.title('3. Histograma de la ROI (escala log)')
    plt.subplot(234), plt.imshow(pasos['binaria'], cmap='gray'), plt.title('4. Pintura: gris > T'), plt.axis('off')
    plt.subplot(235), plt.imshow(pasos['bordes'], cmap='gray'), plt.title('5. Bordes (Canny)'), plt.axis('off')
    plt.subplot(236), plt.imshow(rgb(con_segmentos))
    plt.title(f"6. HoughLinesP: {len(pasos['izquierda'])} izq + {len(pasos['derecha'])} der "
              f"(amarillo), {len(pasos['segmentos']) - len(pasos['izquierda']) - len(pasos['derecha'])} descartados (rojo)",
              fontsize=9)
    plt.axis('off')
    mostrar_figura(f'{nombre}_etapas.png')

    resultado = dibujar_carril(frame, rectas, H - 1, y_sup)
    plt.figure(figsize=(10, 6))
    plt.imshow(rgb(resultado)), plt.title(f'{nombre}: carril detectado (frame 0)'), plt.axis('off')
    mostrar_figura(f'{nombre}_resultado.png')


def procesar_video(nombre):
    cap = cv2.VideoCapture(os.path.join(CARPETA_VIDEOS, nombre + '.mp4'))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    archivo_salida = os.path.join(CARPETA_SALIDA, nombre + '_carril.mp4')
    out = cv2.VideoWriter(archivo_salida, cv2.VideoWriter_fourcc(*'mp4v'), fps, (W, H))
    print(f'\n=== {nombre}.mp4: {W}x{H}, {fps} fps ===')

    roi, vertices = mascara_roi(H, W)
    y_sup = int(ROI_Y_SUP * H)
    ultimas = [None, None]          # última recta válida de cada lado
    umbrales, sin_deteccion, n = [], [0, 0], 0

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        rectas, pasos = procesar_frame(frame, roi)
        umbrales.append(pasos['T'])
        if n == 0:
            mostrar_etapas(nombre, frame, roi, vertices, rectas, pasos)

        # Si en un frame no aparece alguna de las líneas (por ejemplo, entre dos trazos de la línea
        # discontinua), se mantiene la del frame anterior: el carril no cambia de golpe entre frames.
        for i in range(2):
            if rectas[i] is None:
                sin_deteccion[i] += 1
            else:
                ultimas[i] = rectas[i]

        resultado = dibujar_carril(frame, ultimas, H - 1, y_sup)
        out.write(resultado)
        if MOSTRAR:
            cv2.imshow(f'{nombre} - carril detectado (q para salir)', cv2.resize(resultado, (W // 2, H // 2)))
            if cv2.waitKey(25) & 0xFF == ord('q'):
                break
        n += 1

    cap.release()
    out.release()
    if MOSTRAR:
        cv2.destroyAllWindows()

    print(f'Frames procesados: {n}')
    print(f'Umbral de Otsu por frame: min {min(umbrales):.0f}, max {max(umbrales):.0f}, medio {np.mean(umbrales):.1f}')
    print(f'Frames sin detección (se usó la recta anterior): izquierda {sin_deteccion[0]}, derecha {sin_deteccion[1]}')
    print(f'Video guardado en: {archivo_salida}')


for nombre in VIDEOS:
    procesar_video(nombre)
