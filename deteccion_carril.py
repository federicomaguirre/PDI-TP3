# TP3 - Problema: Detección de carril
#   A. Detectar el carril por el que circula el auto, detectando las dos líneas que lo delimitan
#   B. Generar y guardar cada video con las líneas del carril resaltadas en azul
#
# Pipeline por frame (todo con funciones vistas en clase):
#   1. ROI trapezoidal con cv2.fillPoly (AYUDA #2 del enunciado): solo la calzada delante del auto.
#   2. Escala de grises + umbral de Otsu calculado SOLO con los píxeles de la ROI (U3): separa la pintura
#      (clara) del asfalto (oscuro). El umbral se recalcula en cada frame: no hay umbral de intensidad fijo.
#   3. Transformada de Hough cv2.HoughLines (U3) sobre cada mitad de la imagen binaria: cada píxel de pintura
#      vota por todas las rectas (rho, theta) que pasan por él y nos quedamos con la recta MÁS VOTADA cuyo
#      ángulo corresponde a ese lado del carril.
#   4. Se dibujan las dos rectas en azul y se guarda el video (cv2.VideoWriter, ejemplo de la cátedra).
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

# Hough: rho = 1 píxel y theta = 1 grado, como en clase. El umbral de votos solo descarta rectas sin apoyo
# (no elige la línea: la elegida es siempre la más votada). Está en fracción de la altura de la ROI para que
# no dependa de la resolución del video.
HOUGH_VOTOS = 0.10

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


def es_del_lado(theta, lado):
    """theta es el ángulo de la NORMAL a la recta (x*cos(theta) + y*sin(theta) = rho), con el eje y hacia abajo.
    La línea izquierda del carril sube hacia la derecha: su normal apunta abajo-derecha, 0 < theta < 90°.
    La línea derecha sube hacia la izquierda: su normal apunta abajo-izquierda, 90° < theta < 180°.
    theta = 90° es una recta horizontal, que nunca es una línea del carril."""
    if lado == 'izquierda':
        return 0 < theta < np.pi / 2
    return np.pi / 2 < theta < np.pi


def detectar_linea(binaria, lado, alto_roi):
    """Hough (U3) sobre la mitad de la imagen binaria que corresponde al lado. cv2.HoughLines devuelve las
    rectas ordenadas de más a menos votadas: la primera que tiene el ángulo del lado es la línea del carril.
    Devuelve (rho, theta), o None si no hay ninguna, y la lista de rectas candidatas (para mostrarlas)."""
    W = binaria.shape[1]
    mitad = binaria.copy()
    if lado == 'izquierda':
        mitad[:, W // 2:] = 0
    else:
        mitad[:, :W // 2] = 0
    lineas = cv2.HoughLines(mitad, rho=1, theta=np.pi / 180, threshold=int(HOUGH_VOTOS * alto_roi))
    if lineas is None:
        return None, []
    candidatas = [(float(rho), float(theta)) for rho, theta in lineas.reshape(-1, 2) if es_del_lado(theta, lado)]
    if len(candidatas) == 0:
        return None, []
    return candidatas[0], candidatas


def x_de_la_recta(recta, y):
    """De x*cos(theta) + y*sin(theta) = rho (U3) se despeja x. cos(theta) no es 0 porque nunca se aceptan
    rectas horizontales (theta = 90°)."""
    rho, theta = recta
    return int((rho - y * np.sin(theta)) / np.cos(theta))


def dibujar_recta(img, recta, y_inf, y_sup, color, grosor):
    cv2.line(img, (x_de_la_recta(recta, y_inf), y_inf), (x_de_la_recta(recta, y_sup), y_sup), color, grosor)


def dibujar_carril(frame, rectas, y_inf, y_sup):
    salida = frame.copy()
    for recta in rectas:
        if recta is not None:
            dibujar_recta(salida, recta, y_inf, y_sup, AZUL, GROSOR)
    return salida


def procesar_frame(frame, roi):
    """Pipeline completo de un frame. Devuelve las dos rectas y los pasos intermedios."""
    H = frame.shape[0]
    alto_roi = H - int(ROI_Y_SUP * H)
    gris, T, binaria = segmentar_pintura(frame, roi)
    izquierda, candidatas_izq = detectar_linea(binaria, 'izquierda', alto_roi)
    derecha, candidatas_der = detectar_linea(binaria, 'derecha', alto_roi)
    # Para la figura alcanza con las 10 más votadas de cada lado
    return [izquierda, derecha], dict(gris=gris, T=T, binaria=binaria,
                                      candidatas=candidatas_izq[:10] + candidatas_der[:10])


def mostrar_etapas(nombre, frame, roi, vertices, rectas, pasos):
    """Figura con las etapas del procesamiento de un frame (para el informe)."""
    H, W = frame.shape[:2]
    y_sup = int(ROI_Y_SUP * H)
    rgb = lambda img: cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    con_roi = frame.copy()
    for i in range(4):          # contorno del trapecio
        p1, p2 = vertices[i], vertices[(i + 1) % 4]
        cv2.line(con_roi, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), (0, 255, 0), 3)

    # Rectas candidatas de Hough (rojo) y la más votada de cada lado (amarillo)
    con_rectas = cv2.cvtColor(pasos['binaria'], cv2.COLOR_GRAY2BGR)
    cv2.line(con_rectas, (W // 2, y_sup), (W // 2, H - 1), (255, 255, 255), 1)   # división en mitades
    for recta in pasos['candidatas'][::-1]:
        dibujar_recta(con_rectas, recta, H - 1, y_sup, (0, 0, 255), 1)
    for recta in rectas:
        if recta is not None:
            dibujar_recta(con_rectas, recta, H - 1, y_sup, (0, 255, 255), 2)

    plt.figure(figsize=(15, 9))
    plt.suptitle(f'{nombre}: etapas del procesamiento (frame 0)')
    plt.subplot(231), plt.imshow(rgb(con_roi)), plt.title('1. Frame original + ROI (fillPoly)'), plt.axis('off')
    plt.subplot(232), plt.imshow(pasos['gris'] * (roi > 0), cmap='gray'), plt.title('2. Grises dentro de la ROI'), plt.axis('off')
    plt.subplot(233)
    plt.hist(pasos['gris'][roi > 0].flatten(), bins=256, range=(0, 256))
    plt.axvline(pasos['T'], color='r', label=f"Otsu T = {pasos['T']:.0f}")
    plt.ylim([0, 1000]), plt.legend(), plt.title('3. Histograma de la ROI (eje y recortado)')
    plt.subplot(234), plt.imshow(pasos['binaria'], cmap='gray'), plt.title('4. Pintura: gris > T'), plt.axis('off')
    plt.subplot(235), plt.imshow(rgb(con_rectas))
    plt.title('5. Hough por mitad: 10 más votadas de cada lado (rojo), la ganadora (amarillo)', fontsize=9)
    plt.axis('off')
    plt.subplot(236), plt.imshow(rgb(dibujar_carril(frame, rectas, H - 1, y_sup))), plt.title('6. Carril detectado')
    plt.axis('off')
    mostrar_figura(f'{nombre}_etapas.png')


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

        # Si en un frame no aparece alguna de las líneas se mantiene la del frame anterior:
        # el carril no cambia de golpe entre dos frames consecutivos (1/25 s).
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
