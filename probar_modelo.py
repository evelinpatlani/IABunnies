"""
Prueba el modelo a color entrenado con EntrenamientoAlt.py.

Uso (desde la carpeta del proyecto, donde están model/ y recortar_rostros.py):
    python probar_modelo.py foto1.jpg foto2.jpg           # imágenes sueltas
    python probar_modelo.py pruebas/Jared --esperada Jared # una carpeta; calcula el acierto
    python probar_modelo.py video.mp4 --esperada Karen     # un video (3 fotogramas por segundo)
    python probar_modelo.py --camara                       # cámara en vivo (ESC para salir)

Opciones:
    --recortado    las imágenes ya son recortes de rostro (no detectar)
    --umbral 0.7   por debajo de esta confianza se muestra "Desconocido"
                   (es solo orientativo: una red así casi siempre está "muy segura")
"""
import argparse
import os
import cv2
import numpy as np

EXT = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
VIDEOS = ('.mp4', '.mov', '.mkv', '.avi', '.3gp')
TAM = 150


def cargar_clases(ruta='model/clases.txt'):
    with open(ruta) as f:
        return [l.strip() for l in f if l.strip()]


def cargar_modelo(ruta='model/modelo_entrenado.keras'):
    import keras
    return keras.saving.load_model(ruta)


def predecir(modelo, rostro_bgr):
    """rostro_bgr: recorte de OpenCV (BGR). El modelo se entrenó con RGB y SIN dividir
    entre 255 (la normalización va dentro del modelo). La salida son logits -> softmax."""
    rgb = cv2.cvtColor(cv2.resize(rostro_bgr, (TAM, TAM)), cv2.COLOR_BGR2RGB)
    x = rgb.astype('float32')[None]
    logits = np.array(modelo(x, training=False))[0]
    e = np.exp(logits - logits.max())
    return e / e.sum()


def recortar(img_bgr, detectar=True, tolerante=True):
    """Devuelve (rostro, caja) o (None, None)."""
    if not detectar:
        return img_bgr, None
    from recortar_rostros import detectar_rostro   # mismo detector que en el entrenamiento
    caja, _ = detectar_rostro(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), tolerante)
    if caja is None:
        return None, None
    x, y, w, h = caja
    x, y = max(x, 0), max(y, 0)
    r = img_bgr[y:y + h, x:x + w]
    return (r, caja) if r.size else (None, None)


def etiqueta(clases, probs, umbral):
    i = int(np.argmax(probs))
    return (clases[i] if probs[i] >= umbral else 'Desconocido'), i, float(probs[i])


def resumen(resultados, clases, esperada):
    total = len(resultados)
    if not total:
        print('\nNo hubo ninguna predicción.')
        return
    cuenta = {}
    for nombre in resultados:
        cuenta[nombre] = cuenta.get(nombre, 0) + 1
    print(f'\n=== Resumen ({total} predicciones) ===')
    for nombre, n in sorted(cuenta.items(), key=lambda kv: -kv[1]):
        print(f'  {nombre:15s} {n:4d}  ({100 * n / total:.1f}%)')
    if esperada:
        ok = cuenta.get(esperada, 0)
        print(f'  Acierto para "{esperada}": {100 * ok / total:.1f}%')


def probar_imagenes(modelo, clases, rutas, a):
    resultados, sin_cara = [], 0
    for ruta in rutas:
        img = cv2.imread(ruta)
        if img is None:
            continue
        rostro, _ = recortar(img, not a.recortado)
        if rostro is None:
            sin_cara += 1
            print(f'{os.path.basename(ruta)}: no se encontró rostro')
            continue
        nombre, i, p = etiqueta(clases, predecir(modelo, rostro), a.umbral)
        resultados.append(nombre)
        print(f'{os.path.basename(ruta)}: {nombre} ({100 * p:.1f}%)')
    if sin_cara:
        print(f'\nSin rostro detectado: {sin_cara}')
    resumen(resultados, clases, a.esperada)


def probar_video(modelo, clases, ruta, a):
    if not os.path.isfile(ruta):
        print(f'[error] No existe el video: {ruta}  (estás en {os.getcwd()})')
        return
    cap = cv2.VideoCapture(ruta)
    if not cap.isOpened():
        print(f'[error] OpenCV no pudo abrir el video: {ruta}')
        return
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    paso = max(1, int(fps / 3))
    n, analizados, resultados = 0, 0, []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        n += 1
        if n % paso:
            continue
        analizados += 1
        rostro, _ = recortar(frame, not a.recortado)
        if rostro is None:
            continue
        nombre, _, _ = etiqueta(clases, predecir(modelo, rostro), a.umbral)
        resultados.append(nombre)
    cap.release()
    print(f'{os.path.basename(ruta)}: {n} fotogramas leídos, {analizados} analizados, '
          f'{len(resultados)} con rostro')
    if n == 0:
        print('[aviso] El video se abrió pero no devolvió fotogramas (¿archivo dañado?).')
    elif not resultados:
        print('[aviso] No se detectó ningún rostro en los fotogramas analizados.')
    resumen(resultados, clases, a.esperada)


def camara(modelo, clases, a):
    cap = cv2.VideoCapture(a.indice, cv2.CAP_V4L2) if os.name == 'posix' else cv2.VideoCapture(a.indice)
    if not cap.isOpened():
        print(f'[error] No se pudo abrir la cámara {a.indice}. Prueba con --indice 1 o 2 '
              '(mira cuáles existen con: ls /dev/video*) y revisa que otra app no la esté usando.')
        return
    print('Cámara abierta. Pulsa ESC en la ventana para salir.')
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        rostro, caja = recortar(frame, True, tolerante=False)
        if rostro is not None:
            nombre, _, p = etiqueta(clases, predecir(modelo, rostro), a.umbral)
            x, y, w, h = caja
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
            cv2.putText(frame, f'{nombre} {100 * p:.0f}%', (x, max(y - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)
        cv2.imshow('Prediccion de rostros', frame)
        if cv2.waitKey(1) == 27:
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Prueba el modelo de reconocimiento de rostros.')
    p.add_argument('entradas', nargs='*', help='imágenes, carpetas o un video')
    p.add_argument('--camara', action='store_true')
    p.add_argument('--indice', type=int, default=0, help='número de cámara (default 0 = /dev/video0)')
    p.add_argument('--esperada', help='nombre de la persona correcta (para calcular el acierto)')
    p.add_argument('--recortado', action='store_true')
    p.add_argument('--umbral', type=float, default=0.0)
    a = p.parse_args()

    clases = cargar_clases()
    modelo = cargar_modelo()
    print('Clases:', clases)

    if a.camara:
        camara(modelo, clases, a)
    else:
        rutas = []
        for e in a.entradas:
            if not os.path.exists(e):
                print(f'[error] No existe: {e}  (estás en {os.getcwd()})')
            elif os.path.isdir(e):
                rutas += [os.path.join(e, f) for f in sorted(os.listdir(e)) if f.lower().endswith(EXT)]
            elif e.lower().endswith(VIDEOS):
                probar_video(modelo, clases, e, a)
            else:
                rutas.append(e)
        if rutas:
            probar_imagenes(modelo, clases, rutas, a)
        elif not a.entradas:
            print('Indica imágenes, una carpeta, un video o --camara (ver -h).')
