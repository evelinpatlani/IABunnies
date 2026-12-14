"""
Cliente para el modelo servido con TensorFlow Serving (Docker).

Uso (desde ~/IABunnies, con el contenedor corriendo):
    python predecir_serving.py foto.jpg                 # detecta y recorta el rostro
    python predecir_serving.py data/Karen/rostro_0.jpg --recortado
    python predecir_serving.py foto.jpg --url http://localhost:8501

El modelo espera: RGB, 150x150, valores 0-255 (SIN dividir entre 255; la normalización
va dentro del modelo). Devuelve logits; aquí se convierten a porcentajes con softmax.
"""
import argparse
import json
import cv2
import numpy as np
import requests

NOMBRE_MODELO = 'reconocimiento-rostro'


def cargar_clases(ruta='model/clases.txt'):
    with open(ruta) as f:
        return [l.strip() for l in f if l.strip()]


def preparar(img_bgr, detectar):
    if detectar:
        from recortar_rostros import detectar_rostro
        caja, _ = detectar_rostro(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), True)
        if caja is None:
            return None
        x, y, w, h = caja
        img_bgr = img_bgr[max(y, 0):y + h, max(x, 0):x + w]
    rgb = cv2.cvtColor(cv2.resize(img_bgr, (150, 150)), cv2.COLOR_BGR2RGB)
    return rgb.astype('float32')


def softmax(v):
    e = np.exp(v - np.max(v))
    return e / e.sum()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('imagen')
    p.add_argument('--url', default='http://localhost:8501')
    p.add_argument('--recortado', action='store_true', help='la imagen ya es un recorte de rostro')
    a = p.parse_args()

    img = cv2.imread(a.imagen)
    if img is None:
        raise SystemExit(f'No se pudo leer la imagen: {a.imagen}')
    x = preparar(img, not a.recortado)
    if x is None:
        raise SystemExit('No se encontró ningún rostro en la imagen.')

    clases = cargar_clases()
    r = requests.post(f'{a.url}/v1/models/{NOMBRE_MODELO}:predict',
                      data=json.dumps({'instances': [x.tolist()]}), timeout=60)
    if r.status_code != 200:
        raise SystemExit(f'Error {r.status_code}: {r.text[:500]}')
    probs = softmax(np.array(r.json()['predictions'][0]))
    for i in np.argsort(-probs):
        print(f'{clases[i]:12s} {100 * probs[i]:6.2f}%')
