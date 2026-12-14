import os
import shutil
import numpy as np
import keras
from keras import layers
from tensorflow import data as tf_data

# ============ AJUSTES ============
# Nombres IGUALES a las carpetas de data/. El orden de esta lista = número de clase
# (0, 1, 2, ...). Usa el MISMO orden en app.py / PruebaModelo.py al predecir.
listaPersonas = ['Diego_Noe', 'Evelin', 'Jared', 'Jesus', 'Karen']
# =================================

# Mueve (no borra) los archivos que no son JPEG válidos a data_descartadas/
num_skipped = 0
for folder_name in listaPersonas:
    folder_path = os.path.join("data", folder_name)
    for fname in os.listdir(folder_path):
        fpath = os.path.join(folder_path, fname)
        try:
            fobj = open(fpath, "rb")
            is_jfif = b"JFIF" in fobj.peek(10)
        finally:
            fobj.close()

        if not is_jfif:
            num_skipped += 1
            destino = os.path.join("data_descartadas", folder_name)
            os.makedirs(destino, exist_ok=True)
            shutil.move(fpath, os.path.join(destino, fname))

print(f"Archivos movidos a data_descartadas: {num_skipped}.")


image_size = (150, 150)
batch_size = 16   # el original (255) agota la memoria con este modelo en un PC normal

train_ds, val_ds = keras.utils.image_dataset_from_directory(
    "data",
    class_names=listaPersonas,
    validation_split=0.2,
    subset="both",
    seed=1337,
    image_size=image_size,
    batch_size=batch_size,
)


data_augmentation_layers = [
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
]


def data_augmentation(images):
    for layer in data_augmentation_layers:
        images = layer(images)
    return images


# Aplica el aumento de datos solo al conjunto de entrenamiento
train_ds = train_ds.map(
    lambda img, label: (data_augmentation(img), label),
    num_parallel_calls=tf_data.AUTOTUNE,
)

train_ds = train_ds.prefetch(tf_data.AUTOTUNE)
val_ds = val_ds.prefetch(tf_data.AUTOTUNE)


def make_model(input_shape, num_classes):
    inputs = keras.Input(shape=input_shape)

    # Entry block
    x = layers.Rescaling(1.0 / 255)(inputs)
    x = layers.Conv2D(128, 3, strides=2, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    previous_block_activation = x  # Set aside residual

    for size in [256, 512, 728]:
        x = layers.Activation("relu")(x)
        x = layers.SeparableConv2D(size, 3, padding="same")(x)
        x = layers.BatchNormalization()(x)

        x = layers.Activation("relu")(x)
        x = layers.SeparableConv2D(size, 3, padding="same")(x)
        x = layers.BatchNormalization()(x)

        x = layers.MaxPooling2D(3, strides=2, padding="same")(x)

        # Project residual
        residual = layers.Conv2D(size, 1, strides=2, padding="same")(
            previous_block_activation
        )
        x = layers.add([x, residual])  # Add back residual
        previous_block_activation = x  # Set aside next residual

    x = layers.SeparableConv2D(1024, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.GlobalAveragePooling2D()(x)
    if num_classes == 2:
        units = 1
    else:
        units = num_classes

    x = layers.Dropout(0.25)(x)

    outputs = layers.Dense(units, activation=None)(x)
    return keras.Model(inputs, outputs)


# 3 canales = color (RGB). Keras lee las imágenes en RGB.
model = make_model(input_shape=image_size + (3,), num_classes=len(listaPersonas))

epochs = 25

callbacks = [
    keras.callbacks.EarlyStopping(monitor="val_loss", patience=25, restore_best_weights=True),
    keras.callbacks.ModelCheckpoint("save_at_{epoch}.keras"),
]
model.compile(
    optimizer=keras.optimizers.Adam(3e-4),
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=[keras.metrics.SparseCategoricalAccuracy(name="acc")],
)
model.fit(
    train_ds,
    epochs=epochs,
    callbacks=callbacks,
    validation_data=val_ds,
)


# ---- Guardado ----
os.makedirs("model", exist_ok=True)
model.save("model/modelo_entrenado.keras")      # para cargar con Keras
model.export("reconocimiento-rostro/1")         # SavedModel para TensorFlow Serving
with open("model/clases.txt", "w") as f:        # número de clase -> persona
    f.write("\n".join(listaPersonas))


# ---- Prueba rápida con una imagen de entrenamiento ----
carpeta = os.path.join("data", listaPersonas[0])
muestra = os.path.join(carpeta, sorted(os.listdir(carpeta))[0])
img = keras.utils.load_img(muestra, target_size=image_size)
img_array = keras.utils.img_to_array(img)
img_array = keras.ops.expand_dims(img_array, 0)  # Create batch axis

predictions = model.predict(img_array)
probs = np.array(keras.ops.softmax(predictions[0]))
for nombre, p in zip(listaPersonas, probs):
    print(f"{nombre}: {100 * p:.2f}%")
print("Imagen de prueba:", muestra)
