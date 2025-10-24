# ============================================
# FASHION-MNIST con CNN (TensorFlow / Keras)
# ============================================

import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import fashion_mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing import image
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

# -----------------------------
# 1. Cargar y preparar los datos
# -----------------------------
(x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()

# Normalización
x_train = x_train / 255.0
x_test = x_test / 255.0

# Redimensionar para CNN
x_train = x_train.reshape(-1, 28, 28, 1)
x_test = x_test.reshape(-1, 28, 28, 1)

# One-hot encoding
y_train_cat = to_categorical(y_train, 10)
y_test_cat = to_categorical(y_test, 10)

# -----------------------------
# 2. Definir arquitectura CNN
# -----------------------------
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
    MaxPooling2D(2,2),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.3),
    Dense(10, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

# -----------------------------
# 3. Entrenar modelo
# -----------------------------
history = model.fit(x_train, y_train_cat, epochs=3, validation_split=0.2, batch_size=128, verbose=2)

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
# 5. Métricas adicionales
# -----------------------------
y_pred = np.argmax(model.predict(x_test), axis=1)
print("\nReporte de Clasificación:")
print(classification_report(y_test, y_pred, digits=4))

# Matriz de confusión
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Matriz de Confusión")
plt.xlabel("Predicción")
plt.ylabel("Real")
plt.show()

# =======================================================
# 6. Prueba con imágenes del conjunto de test (dataset)
# =======================================================

# Mostrar 4 imágenes del dataset con sus predicciones
plt.figure(figsize=(8, 4))
clases = ['Camiseta/top','Pantalón','Suéter','Vestido','Abrigo','Sandalia','Camisa','Zapatilla','Bolso','Botín']

for i in range(4):
    plt.subplot(1, 4, i+1)
    idx = np.random.randint(0, len(x_test))
    pred = np.argmax(model.predict(x_test[idx].reshape(1,28,28,1)))
    plt.imshow(x_test[idx].reshape(28,28), cmap='gray')
    plt.title(f"Pred: {clases[pred]}\nReal: {clases[y_test[idx]]}")
    plt.axis('off')

plt.tight_layout()
plt.show()


# =======================================================
# 7. Subir y probar con imagen del usuario
# =======================================================
from google.colab import files

print("\n📤 Sube una imagen (.png o .jpg) para probar el modelo")
uploaded = files.upload()

for fn in uploaded.keys():
    path = fn
    # Cargar imagen del usuario
    img = image.load_img(path, color_mode="grayscale", target_size=(28,28))
    img_array = image.img_to_array(img)/255.0
    img_array = img_array.reshape(1,28,28,1)

    # Predicción
    pred = np.argmax(model.predict(img_array))
    
    # Mostrar resultado
    plt.imshow(img_array[0].reshape(28,28), cmap='gray')
    plt.title(f"Predicción: {clases[pred]}")
    plt.axis('off')
    plt.show()