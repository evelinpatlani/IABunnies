"""
Convierte un video en imágenes de rostro (150x150), uno por uno.

    python video_a_imagenes.py videos/Persona3.mp4            # escala de grises (default)
    python video_a_imagenes.py videos/Persona3.mp4 --color    # a color
    python video_a_imagenes.py                                # todos los videos de videos/

El nombre del video es la etiqueta: Persona3.mp4 -> data/Persona3/rostro_0.jpg ...
"""
import argparse
import os
import cv2

EXTENSIONES = ('.mp4', '.mov', '.mkv', '.avi', '.3gp')
detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
if detector.empty():
    raise SystemExit("No se encontró haarcascade_frontalface_default.xml. "
                     "Instala OpenCV 4.x: pip install \"opencv-python<5\"")


def procesar_video(ruta, destino, fotos, size, color, forzar, salto_manual=None):
    nombre = os.path.splitext(os.path.basename(ruta))[0]
    salida = os.path.join(destino, nombre)

    if os.path.isdir(salida) and os.listdir(salida):
        if not forzar:
            print(f'[omitido] {nombre}: ya tiene imágenes en {salida} (usa --forzar)')
            return
        for f in os.listdir(salida):
            os.remove(os.path.join(salida, f))

    video = cv2.VideoCapture(ruta)
    if not video.isOpened():
        print(f'[error] No se pudo abrir {ruta}')
        return

    total = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    os.makedirs(salida, exist_ok=True)
    salto = salto_manual or max(1, total // (fotos * 2))

    guardadas, n = 0, 0
    while guardadas < fotos:
        ok, frame = video.read()
        if not ok:
            break
        n += 1
        if n % salto != 0:
            continue

        gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        caras = detector.detectMultiScale(gris, 1.3, 5, minSize=(80, 80))
        if len(caras) == 0:
            continue

        x, y, w, h = max(caras, key=lambda c: c[2] * c[3])
        origen = frame if color else gris          # recorte de color o de grises
        rostro = cv2.resize(origen[y:y + h, x:x + w], (size, size),
                            interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(os.path.join(salida, f'rostro_{guardadas}.jpg'), rostro)
        guardadas += 1

    video.release()
    aviso = '' if guardadas >= fotos else '  <-- menos de lo esperado'
    print(f'[listo] {nombre}: {guardadas} imágenes (frames totales: {total}){aviso}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Convierte videos en imágenes de rostros.')
    p.add_argument('videos', nargs='*', help='Video(s). Sin argumentos: toda la carpeta videos/')
    p.add_argument('--destino', default='data')
    p.add_argument('--fotos', type=int, default=500)
    p.add_argument('--size', type=int, default=150)
    p.add_argument('--color', action='store_true', help='Guardar a color (default: grises)')
    p.add_argument('--forzar', action='store_true')
    p.add_argument('--salto', type=int, default=None, help='Leer 1 de cada N frames (menor = más candidatos)')
    a = p.parse_args()

    rutas = a.videos or [os.path.join('videos', f) for f in sorted(os.listdir('videos'))
                         if f.lower().endswith(EXTENSIONES)]
    for r in rutas:
        procesar_video(r, a.destino, a.fotos, a.size, a.color, a.forzar, a.salto)
