"""
Recorta los rostros de fotos completas (Haar cascade, recorte ajustado a la cara,
igual que AlmacenarRostros.py y PruebaModelo.py).

Uso:
    python recortar_rostros.py fotos_originales --destino data
    python recortar_rostros.py fotos_originales --destino data --tolerante   # rostros girados / de perfil
    python recortar_rostros.py fotos_originales --destino data --gris        # guardar en grises

Estructura de entrada (una carpeta por persona; el nombre = etiqueta):
    fotos_originales/Jared/foto1.jpg ...
Salida:
    data/Jared/rostro_0.jpg, rostro_1.jpg ...   (150x150)

--tolerante prueba, en este orden, hasta encontrar una cara:
    1. frontal estricto  2. frontal permisivo  3. frontales alternativos (alt2, alt)
    4. con contraste mejorado  5. perfil derecho  6. perfil izquierdo (imagen espejada)
"""
import argparse
import os
import cv2

EXT = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')


def cargar(nombre):
    c = cv2.CascadeClassifier(cv2.data.haarcascades + nombre)
    return None if c.empty() else c


frontal = cargar('haarcascade_frontalface_default.xml')
alt2 = cargar('haarcascade_frontalface_alt2.xml')
alt = cargar('haarcascade_frontalface_alt.xml')
perfil = cargar('haarcascade_profileface.xml')


def mayor(caras):
    return max(caras, key=lambda c: c[2] * c[3])


def intentar(det, img, factor, vecinos, minimo=40):
    if det is None:
        return None
    caras = det.detectMultiScale(img, factor, vecinos, minSize=(minimo, minimo))
    return mayor(caras) if len(caras) else None


def detectar_rostro(gris, tolerante=False, max_lado=1000):
    """Devuelve ((x, y, w, h), metodo) de la cara más grande, o (None, None)."""
    alto, ancho = gris.shape
    escala = min(1.0, max_lado / max(alto, ancho))   # fotos de celular son enormes
    chica = cv2.resize(gris, None, fx=escala, fy=escala) if escala < 1 else gris
    W = chica.shape[1]

    def salida(caja, metodo, espejo=False):
        x, y, w, h = [int(v) for v in caja]
        if espejo:
            x = W - x - w
        return (int(x / escala), int(y / escala), int(w / escala), int(h / escala)), metodo

    # 1 y 2: igual que el resto del proyecto
    for factor, vecinos, nombre in ((1.3, 5, 'frontal'), (1.1, 4, 'frontal permisivo')):
        c = intentar(frontal, chica, factor, vecinos)
        if c is not None:
            return salida(c, nombre)
    if not tolerante:
        return None, None

    # 3: otros clasificadores frontales
    for det, nombre in ((alt2, 'frontal alt2'), (alt, 'frontal alt')):
        c = intentar(det, chica, 1.1, 3)
        if c is not None:
            return salida(c, nombre)

    # 4: mejorar contraste (útil con mala luz)
    eq = cv2.equalizeHist(chica)
    for det, nombre in ((frontal, 'frontal contraste'), (alt2, 'alt2 contraste')):
        c = intentar(det, eq, 1.1, 3)
        if c is not None:
            return salida(c, nombre)

    # 5 y 6: perfil (el clasificador solo ve un lado; el otro, con la imagen espejada)
    c = intentar(perfil, chica, 1.1, 3)
    if c is not None:
        return salida(c, 'perfil')
    c = intentar(perfil, cv2.flip(chica, 1), 1.1, 3)
    if c is not None:
        return salida(c, 'perfil espejo', espejo=True)
    return None, None


def imagenes_de(carpeta):
    return sorted(f for f in os.listdir(carpeta) if f.lower().endswith(EXT))


def procesar_persona(nombre, carpeta_origen, destino, size, gris, forzar, tolerante):
    salida = os.path.join(destino, nombre)
    existentes = os.listdir(salida) if os.path.isdir(salida) else []
    if existentes and not forzar:
        print(f'[omitido] {nombre}: {salida} ya tiene {len(existentes)} archivos (usa --forzar)')
        return
    os.makedirs(salida, exist_ok=True)
    if forzar:
        for f in existentes:
            if f.startswith('rostro_'):
                os.remove(os.path.join(salida, f))

    guardadas, descartadas, por_metodo = 0, [], {}
    for archivo in imagenes_de(carpeta_origen):
        img = cv2.imread(os.path.join(carpeta_origen, archivo))
        if img is None:
            descartadas.append(archivo)
            continue
        caja, metodo = detectar_rostro(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), tolerante)
        if caja is None:
            descartadas.append(archivo)
            continue

        x, y, w, h = caja
        x, y = max(x, 0), max(y, 0)
        rostro = img[y:y + h, x:x + w]
        if rostro.size == 0:
            descartadas.append(archivo)
            continue
        if gris:
            rostro = cv2.cvtColor(rostro, cv2.COLOR_BGR2GRAY)
        rostro = cv2.resize(rostro, (size, size), interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(os.path.join(salida, f'rostro_{guardadas}.jpg'), rostro)
        por_metodo[metodo] = por_metodo.get(metodo, 0) + 1
        guardadas += 1

    print(f'[listo] {nombre}: {guardadas} rostros guardados, {len(descartadas)} descartadas')
    for m, n in sorted(por_metodo.items(), key=lambda kv: -kv[1]):
        print(f'          {n:4d}  {m}')
    if descartadas:
        with open(os.path.join(destino, f'descartadas_{nombre}.txt'), 'w') as f:
            f.write('\n'.join(descartadas))


if __name__ == '__main__':
    if frontal is None:
        raise SystemExit('No se encontró haarcascade_frontalface_default.xml. '
                         'Instala OpenCV 4.x: pip install "opencv-python<5"')
    p = argparse.ArgumentParser(description='Recorta rostros de un dataset de fotos.')
    p.add_argument('origen', help='Carpeta con una subcarpeta por persona')
    p.add_argument('--destino', default='data')
    p.add_argument('--size', type=int, default=150)
    p.add_argument('--gris', action='store_true', help='Guardar en escala de grises')
    p.add_argument('--tolerante', action='store_true', help='Probar más detectores (caras giradas)')
    p.add_argument('--forzar', action='store_true', help='Rehacer aunque ya existan imágenes')
    a = p.parse_args()

    subcarpetas = sorted(d for d in os.listdir(a.origen)
                         if os.path.isdir(os.path.join(a.origen, d)))
    if subcarpetas:
        for persona in subcarpetas:
            procesar_persona(persona, os.path.join(a.origen, persona), a.destino,
                             a.size, a.gris, a.forzar, a.tolerante)
    else:
        procesar_persona(os.path.basename(os.path.abspath(a.origen)), a.origen, a.destino,
                         a.size, a.gris, a.forzar, a.tolerante)
