"""
Revisión rápida de recortes de rostro.

Uso:
    python revisar_rostros.py Jared                 # revisa data/Jared
    python revisar_rostros.py Jared Evelin          # varias personas
    python revisar_rostros.py Jared --data data     # otra carpeta de datos

Cómo funciona:
  1. Ordena los recortes de más sospechoso a menos (por parecido con el resto
     de la persona y por color de piel). Los malos quedan en las primeras hojas.
  2. Guarda hojas numeradas en revision/ (ej. revision/Jared_hoja1.jpg). Ábrelas
     en VS Code o en el visor de imágenes.
  3. Escribe en la terminal los números que NO son cara. Ejemplo:  3 17 45
        ENTER  = ninguno en esta hoja, pasar a la siguiente
        q      = terminar (ya no revisar más hojas)
  4. Los descartados se MUEVEN a descartadas_revision/<Persona>/ (no se borran).
"""
import argparse
import os
import shutil
import cv2
import numpy as np

COLS, FILAS = 10, 6          # 60 recortes por hoja
EXT = ('.jpg', '.jpeg', '.png')


def caracteristicas(ruta):
    img = cv2.imread(ruta, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    gris = cv2.cvtColor(cv2.resize(img, (24, 24)), cv2.COLOR_BGR2GRAY).astype('float32').ravel()
    gris = (gris - gris.mean()) / (gris.std() + 1e-6)
    ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    croma = np.array([ycc[:, :, 1].mean(), ycc[:, :, 2].mean()], dtype='float32')
    return gris, croma


def z(x):
    return (x - x.mean()) / (x.std() + 1e-6)


def ordenar_por_sospecha(carpeta, archivos):
    feats, validos = [], []
    for f in archivos:
        c = caracteristicas(os.path.join(carpeta, f))
        if c is not None:
            feats.append(c)
            validos.append(f)
    ilegibles = [f for f in archivos if f not in validos]
    G = np.array([c[0] for c in feats])
    C = np.array([c[1] for c in feats])
    plantilla = np.median(G, axis=0)
    plantilla /= (np.linalg.norm(plantilla) + 1e-6)
    sim = G @ plantilla / (np.linalg.norm(G, axis=1) + 1e-6)         # parecido al "rostro promedio"
    dist_croma = np.linalg.norm(C - np.median(C, axis=0), axis=1)     # lejos del color de piel típico
    anomalia = -z(sim) + z(dist_croma)
    orden = np.argsort(-anomalia)                                     # más sospechoso primero
    return ilegibles + [validos[i] for i in orden]


def hoja(carpeta, lote, ruta_salida):
    t = 150
    lienzo = np.full((FILAS * t, COLS * t, 3), 255, np.uint8)
    for k, f in enumerate(lote):
        img = cv2.imread(os.path.join(carpeta, f))
        if img is None:
            img = np.zeros((t, t, 3), np.uint8)
        img = cv2.resize(img, (t, t))
        r, c = divmod(k, COLS)
        lienzo[r * t:(r + 1) * t, c * t:(c + 1) * t] = img
        cv2.rectangle(lienzo, (c * t, r * t), (c * t + 34, r * t + 20), (0, 0, 0), -1)
        cv2.putText(lienzo, str(k + 1), (c * t + 3, r * t + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.rectangle(lienzo, (c * t, r * t), ((c + 1) * t - 1, (r + 1) * t - 1), (200, 200, 200), 1)
    cv2.imwrite(ruta_salida, lienzo)


def interpretar(resp, maximo):
    """Convierte el texto escrito en un conjunto de números válidos (1..maximo).
    Si alguien pega dos números sin espacio (ej. 1011) y solo hay una forma válida de
    separarlos (10 y 11), los separa. '0' se ignora."""
    nums, avisos = set(), []
    for tok in resp.replace(',', ' ').split():
        if not tok.isdigit():
            avisos.append(f'"{tok}" no es un número, ignorado')
            continue
        v = int(tok)
        if v == 0:
            continue
        if 1 <= v <= maximo and not tok.startswith('0'):
            nums.add(v)
            continue
        cortes = [] if len(tok) < 3 else [(int(tok[:i]), int(tok[i:])) for i in range(1, len(tok))
                  if tok[i] != '0' and tok[0] != '0'
                  and 1 <= int(tok[:i]) <= maximo and 1 <= int(tok[i:]) <= maximo]
        if len(cortes) == 1:
            a, b = cortes[0]
            nums.update((a, b))
            avisos.append(f'"{tok}" separado como {a} y {b}')
        else:
            avisos.append(f'"{tok}" no se entiende: separa los números con espacios')
    return nums, avisos


def revisar(persona, datos):
    carpeta = os.path.join(datos, persona)
    if not os.path.isdir(carpeta):
        print(f'[error] No existe {carpeta}')
        return
    archivos = sorted(f for f in os.listdir(carpeta) if f.lower().endswith(EXT))
    if not archivos:
        print(f'[error] {carpeta} no tiene imágenes')
        return
    orden = ordenar_por_sospecha(carpeta, archivos)
    os.makedirs('revision', exist_ok=True)
    papelera = os.path.join('descartadas_revision', persona)
    movidos = 0
    por_hoja = COLS * FILAS

    for n, ini in enumerate(range(0, len(orden), por_hoja), start=1):
        lote = orden[ini:ini + por_hoja]
        ruta = os.path.join('revision', f'{persona}_hoja{n}.jpg')
        hoja(carpeta, lote, ruta)
        print(f'\n{persona} - hoja {n}/{(len(orden) + por_hoja - 1) // por_hoja}: abre {ruta}')
        resp = input('Números que NO son cara (ENTER = ninguno, q = terminar): ').strip().lower()
        if resp == 'q':
            break
        nums, avisos = interpretar(resp, len(lote))
        for aviso in avisos:
            print('  (' + aviso + ')')
        for k in sorted(nums):
            if 1 <= k <= len(lote):
                os.makedirs(papelera, exist_ok=True)
                shutil.move(os.path.join(carpeta, lote[k - 1]), os.path.join(papelera, lote[k - 1]))
                movidos += 1
            else:
                print(f'  (número {k} fuera de rango, ignorado)')

    restantes = len([f for f in os.listdir(carpeta) if f.lower().endswith(EXT)])
    print(f'\n[listo] {persona}: {movidos} movidas a {papelera} | quedan {restantes} en {carpeta}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Revisión rápida de recortes de rostro.')
    p.add_argument('personas', nargs='+', help='Nombre(s) de carpeta dentro de data/')
    p.add_argument('--data', default='data')
    a = p.parse_args()
    for persona in a.personas:
        revisar(persona, a.data)
