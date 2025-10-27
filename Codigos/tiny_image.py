# =======================================================
# Tiny ImageNet - Clasificación CNN (Validación interna)
# =======================================================

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
import numpy as np
import os
from google.colab import files
from PIL import Image

# =======================================================
# 1. Configuración
# =======================================================
img_size = (64, 64)
batch_size = 64
base_dir = "/content/tiny-imagenet-200"
train_dir = os.path.join(base_dir, "train")

# =======================================================
# 2. Preprocesamiento y generadores
# =======================================================
# Dividimos el 10% del conjunto de entrenamiento para validación
train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.1
)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='categorical',
    subset='training',
    shuffle=True,
    seed=42
)

val_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='categorical',
    subset='validation',
    shuffle=True,
    seed=42
)

num_classes = len(train_generator.class_indices)
print(f"Clases detectadas: {num_classes}")

# =======================================================
# 3. Visualización de ejemplos del dataset
# =======================================================
x_batch, y_batch = next(train_generator)

plt.figure(figsize=(10, 5))
for i in range(8):
    plt.subplot(2, 4, i + 1)
    plt.imshow(x_batch[i])
    label = list(train_generator.class_indices.keys())[np.argmax(y_batch[i])]
    plt.title(label, fontsize=8)
    plt.axis('off')

plt.suptitle("Ejemplos del conjunto de entrenamiento (Tiny ImageNet)", fontsize=12)
plt.tight_layout()
plt.show()

# =======================================================
# 4. Definición del modelo CNN
# =======================================================
model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(64,64,3)),
    layers.MaxPooling2D((2,2)),

    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),

    layers.Conv2D(128, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),

    layers.Flatten(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(num_classes, activation='softmax')
])

model.summary()

# =======================================================
# 5. Compilación
# =======================================================
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# =======================================================
# 6. Entrenamiento
# =======================================================
history = model.fit(
    train_generator,
    epochs=5,             
    validation_data=val_generator,
    steps_per_epoch=300,    
    validation_steps=100
)

# =======================================================
# 7. Evaluación y métricas
# =======================================================
plt.figure(figsize=(10,4))
plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label='Entrenamiento')
plt.plot(history.history['val_accuracy'], label='Validación')
plt.title('Precisión del modelo')
plt.legend()

plt.subplot(1,2,2)
plt.plot(history.history['loss'], label='Entrenamiento')
plt.plot(history.history['val_loss'], label='Validación')
plt.title('Pérdida del modelo')
plt.legend()
plt.show()

# =======================================================
# 8. Prueba con imagen del usuario
# =======================================================
uploaded = files.upload()

for filename in uploaded.keys():
    path = filename
    img = Image.open(path).convert('RGB').resize(img_size)
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    pred = np.argmax(model.predict(img_array))
    class_names = list(train_generator.class_indices.keys())

    plt.imshow(img)
    plt.title(f"Predicción: {class_names[pred]}")
    plt.axis('off')
    plt.show()
