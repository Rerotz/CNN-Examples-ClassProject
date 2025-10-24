# ======================================================
# SVHN (Street View House Numbers) con CNN
# ======================================================

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.io import loadmat
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing import image
from sklearn.metrics import classification_report, confusion_matrix
from google.colab import files
import urllib.request, os

# -----------------------------
# 1. Descargar y cargar el dataset
# -----------------------------
def download_svhn():
    if not os.path.exists('train_32x32.mat'):
        print("Descargando dataset SVHN...")
        urllib.request.urlretrieve(
            'http://ufldl.stanford.edu/housenumbers/train_32x32.mat',
            'train_32x32.mat')
        urllib.request.urlretrieve(
            'http://ufldl.stanford.edu/housenumbers/test_32x32.mat',
            'test_32x32.mat')

download_svhn()

train = loadmat('train_32x32.mat')
test = loadmat('test_32x32.mat')

x_train = np.moveaxis(train['X'], -1, 0)
y_train = train['y'].flatten()
x_test = np.moveaxis(test['X'], -1, 0)
y_test = test['y'].flatten()

# SVHN etiqueta el dígito "0" como "10", lo corregimos:
y_train[y_train == 10] = 0
y_test[y_test == 10] = 0

x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

y_train_cat = to_categorical(y_train, 10)
y_test_cat = to_categorical(y_test, 10)

print("✅ Dataset cargado correctamente")
print(f"Train shape: {x_train.shape}, Test shape: {x_test.shape}")

# -----------------------------
# 2. Arquitectura CNN (misma base que MNIST/Fashion)
# -----------------------------
model = Sequential([
    Conv2D(32, (3,3), activation='relu', padding='same', input_shape=(32,32,3)),
    BatchNormalization(),
    Conv2D(32, (3,3), activation='relu', padding='same'),
    MaxPooling2D(2,2),
    Dropout(0.25),

    Conv2D(64, (3,3), activation='relu', padding='same'),
    BatchNormalization(),
    Conv2D(64, (3,3), activation='relu', padding='same'),
    MaxPooling2D(2,2),
    Dropout(0.3),

    Conv2D(128, (3,3), activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling2D(2,2),
    Dropout(0.4),

    Flatten(),
    Dense(256, activation='relu'),
    Dropout(0.5),
    Dense(10, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

# -----------------------------
# 3. Entrenamiento
# -----------------------------
history = model.fit(x_train, y_train_cat, epochs=3, batch_size=128,
                    validation_split=0.2, verbose=2)

# -----------------------------
# 4. Evaluación
# -----------------------------
test_loss, test_acc = model.evaluate(x_test, y_test_cat, verbose=0)
print(f"\n🔹 Exactitud en test: {test_acc:.4f}")
print(f"🔹 Pérdida en test: {test_loss:.4f}")

# Curvas de entrenamiento
plt.figure(figsize=(10,4))
plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label='Entrenamiento')
plt.plot(history.history['val_accuracy'], label='Validación')
plt.title('Exactitud')
plt.legend()
plt.subplot(1,2,2)
plt.plot(history.history['loss'], label='Entrenamiento')
plt.plot(history.history['val_loss'], label='Validación')
plt.title('Pérdida')
plt.legend()
plt.show()

# -----------------------------
# 5. Métricas detalladas
# -----------------------------
y_pred = np.argmax(model.predict(x_test), axis=1)
y_true = y_test

print("\nReporte de Clasificación:")
print(classification_report(y_true, y_pred, digits=4))

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Matriz de Confusión")
plt.xlabel("Predicción")
plt.ylabel("Real")
plt.show()

# -----------------------------
# 6. Muestra de predicciones del dataset
# -----------------------------
plt.figure(figsize=(9,4))
for i in range(4):
    plt.subplot(1,4,i+1)
    idx = np.random.randint(0, len(x_test))
    pred = np.argmax(model.predict(x_test[idx].reshape(1,32,32,3)))
    plt.imshow(x_test[idx])
    plt.title(f"Pred: {pred}\nReal: {y_true[idx]}")
    plt.axis('off')
plt.tight_layout()
plt.show()

# -----------------------------
# 7. Subir imagen personalizada (opcional)
# -----------------------------
print("\n📤 Sube una imagen (.png o .jpg) de un dígito real para probar el modelo")
uploaded = files.upload()

for fn in uploaded.keys():
    path = fn
    img = image.load_img(path, target_size=(32,32))
    img_array = image.img_to_array(img)/255.0
    img_array = img_array.reshape(1,32,32,3)
    pred = np.argmax(model.predict(img_array))
    plt.imshow(img)
    plt.title(f"Predicción: {pred}")
    plt.axis('off')
    plt.show()
