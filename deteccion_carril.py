# TP3 PDI - Deteccion de carril
# Detectamos las dos lineas del carril y guardamos cada video con las lineas en azul.
#
# En cada frame armamos una ROI con forma de trapecio sobre la ruta, pasamos a grises
# y umbralamos con Otsu para quedarnos con la pintura. Despues usamos Hough en cada
# mitad, elegimos la linea mas votada de cada lado y la dibujamos en azul.
#
# Hay que correrlo desde la carpeta del TP con los videos en la carpeta videos.
import cv2
import numpy as np
import matplotlib.pyplot as plt

AZUL = (255, 0, 0)      # en BGR


# Busca la linea mas votada de un lado con Hough.
# HoughLines devuelve las lineas de mas votada a menos votada, asi que nos
# quedamos con la primera que tenga el angulo del lado que buscamos.
# Izquierda: theta entre 0 y 90. Derecha: theta entre 90 y 180.
def detectar_linea(img_th, lado, umbral_votos, width):
    mitad = img_th.copy()
    if lado == 'izquierda':
        mitad[:, width//2:] = 0         # borramos la mitad derecha
    else:
        mitad[:, :width//2] = 0         # borramos la mitad izquierda
    lines = cv2.HoughLines(mitad, rho=1, theta=np.pi/180, threshold=umbral_votos)
    if lines is None:
        return None, None
    for i in range(0, len(lines)):
        rho = lines[i][0][0]
        theta = lines[i][0][1]
        if lado == 'izquierda' and theta > 0 and theta < np.pi/2:
            return rho, theta
        if lado == 'derecha' and theta > np.pi/2 and theta < np.pi:
            return rho, theta
    return None, None


# Dibuja la linea desde abajo del frame hasta arriba de la ROI.
# Despejamos x de la ecuacion de la recta: x = (rho - y*sin(theta)) / cos(theta).
def dibujar_linea(img, rho, theta, y1, y2, color, grosor):
    x1 = int((rho - y1*np.sin(theta)) / (np.cos(theta) + np.finfo(np.float64).eps))   # eps para no dividir por cero
    x2 = int((rho - y2*np.sin(theta)) / (np.cos(theta) + np.finfo(np.float64).eps))
    cv2.line(img, (x1, y1), (x2, y2), color, grosor)


for nombre in ['ruta_1', 'ruta_2']:

    # Abrimos el video y preparamos el video de salida
    cap = cv2.VideoCapture('videos/' + nombre + '.mp4')
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    out = cv2.VideoWriter('salida/' + nombre + '_carril.mp4', cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

    # ROI con forma de trapecio usando fillPoly.
    # La camara no se mueve, entonces la ruta siempre esta en la misma zona.
    y_sup = int(0.60*height)                    # borde de arriba del trapecio
    x_inf_izq = int(0.10*width)
    x_sup_izq = int(0.46*width)
    x_sup_der = int(0.54*width)
    x_inf_der = int(0.95*width)
    puntos = np.array([[x_inf_izq, height-1],
                       [x_sup_izq, y_sup],
                       [x_sup_der, y_sup],
                       [x_inf_der, height-1]], dtype=np.int32)
    roi = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(roi, [puntos], 255)
    umbral_votos = int(0.10*(height - y_sup))   # votos minimos para Hough

    linea_izq = None        # ultima linea encontrada de cada lado
    linea_der = None
    n_frame = 0
    umbrales = []           # umbral de Otsu de cada frame
    sin_izq = 0             # frames donde no se encontro la linea
    sin_der = 0

    while (cap.isOpened()):
        ret, frame = cap.read()
        if ret==True:
            # Pasamos a escala de grises
            gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # Calculamos Otsu solo con los pixeles de la ROI.
            # Asi el cielo no cambia el umbral.
            T_otsu, _ = cv2.threshold(gris[roi > 0], thresh=127, maxval=255, type=cv2.THRESH_OTSU)
            _, img_th = cv2.threshold(gris, thresh=T_otsu, maxval=255, type=cv2.THRESH_BINARY)
            img_th = cv2.bitwise_and(img_th, img_th, mask=roi)      # dejamos solo la ROI
            umbrales.append(T_otsu)

            # Buscamos una linea en cada mitad con Hough
            izq = detectar_linea(img_th, 'izquierda', umbral_votos, width)
            der = detectar_linea(img_th, 'derecha', umbral_votos, width)

            # Si no encontramos una linea usamos la del frame anterior
            if izq[0] is not None:
                linea_izq = izq
            else:
                sin_izq += 1
            if der[0] is not None:
                linea_der = der
            else:
                sin_der += 1

            # Dibujamos las lineas del carril en azul
            resultado = frame.copy()
            if linea_izq is not None:
                dibujar_linea(resultado, linea_izq[0], linea_izq[1], height-1, y_sup, AZUL, 8)
            if linea_der is not None:
                dibujar_linea(resultado, linea_der[0], linea_der[1], height-1, y_sup, AZUL, 8)

            # Mostramos las etapas del primer frame
            if n_frame == 0:
                print('Umbral de Otsu:', T_otsu)
                frame_roi = frame.copy()
                # Dibujamos el borde del trapecio
                cv2.line(frame_roi, (x_inf_izq, height-1), (x_sup_izq, y_sup), (0, 255, 0), 3)
                cv2.line(frame_roi, (x_sup_izq, y_sup), (x_sup_der, y_sup), (0, 255, 0), 3)
                cv2.line(frame_roi, (x_sup_der, y_sup), (x_inf_der, height-1), (0, 255, 0), 3)
                cv2.line(frame_roi, (x_inf_der, height-1), (x_inf_izq, height-1), (0, 255, 0), 3)
                img_lineas = cv2.cvtColor(img_th, cv2.COLOR_GRAY2RGB)
                if izq[0] is not None:
                    dibujar_linea(img_lineas, izq[0], izq[1], height-1, y_sup, (255, 255, 0), 3)
                if der[0] is not None:
                    dibujar_linea(img_lineas, der[0], der[1], height-1, y_sup, (255, 255, 0), 3)

                plt.figure()
                plt.suptitle('Etapas del primer frame de ' + nombre)
                plt.subplot(231), plt.imshow(cv2.cvtColor(frame_roi, cv2.COLOR_BGR2RGB)), plt.title('1. ROI'), plt.xticks([]), plt.yticks([])
                plt.subplot(232), plt.imshow(cv2.bitwise_and(gris, gris, mask=roi), cmap='gray'), plt.title('2. Grises'), plt.xticks([]), plt.yticks([])
                plt.subplot(233), plt.hist(gris[roi > 0].flatten(), 256, range=[0, 256]), plt.axvline(T_otsu, color='r'), plt.ylim([0, 1000]), plt.title(f'3. Histograma, Otsu {T_otsu:.0f}')
                plt.subplot(234), plt.imshow(img_th, cmap='gray'), plt.title('4. Umbral Otsu'), plt.xticks([]), plt.yticks([])
                plt.subplot(235), plt.imshow(img_lineas), plt.title('5. Lineas de Hough'), plt.xticks([]), plt.yticks([])
                plt.subplot(236), plt.imshow(cv2.cvtColor(resultado, cv2.COLOR_BGR2RGB)), plt.title('6. Carril detectado'), plt.xticks([]), plt.yticks([])
                plt.show()

            # Mostramos el resultado y lo grabamos
            frame_show = cv2.resize(resultado, dsize=(int(width/3), int(height/3)))
            cv2.imshow('Frame', frame_show)
            out.write(resultado)
            n_frame += 1
            if cv2.waitKey(25) & 0xFF == ord('q'):
                break
        else:
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()

    # Resumen del video
    print(nombre)
    print('Frames:', n_frame)
    print('Umbral de Otsu: entre', min(umbrales), 'y', max(umbrales))
    print('Frames sin deteccion: izquierda', sin_izq, '- derecha', sin_der)
