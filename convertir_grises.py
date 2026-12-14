"""
Convierte a escala de grises todas las imágenes de un dataset (conserva
la estructura de carpetas por persona).

Uso:
    python convertir_grises.py data_color data_gris
"""
import argparse
import os
import cv2

EXT = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')

if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Convierte un dataset a escala de grises.')
    p.add_argument('origen')
    p.add_argument('destino')
    a = p.parse_args()

    total, fallidas = 0, 0
    for raiz, _, archivos in os.walk(a.origen):
        rel = os.path.relpath(raiz, a.origen)
        salida = os.path.normpath(os.path.join(a.destino, rel))
        imgs = [f for f in archivos if f.lower().endswith(EXT)]
        if not imgs:
            continue
        os.makedirs(salida, exist_ok=True)
        for f in imgs:
            img = cv2.imread(os.path.join(raiz, f), cv2.IMREAD_GRAYSCALE)
            if img is None:
                fallidas += 1
                continue
            cv2.imwrite(os.path.join(salida, f), img)
            total += 1
        print(f'[listo] {rel}: {len(imgs)} imágenes')

    print(f'Convertidas: {total} | No se pudieron leer: {fallidas}')
