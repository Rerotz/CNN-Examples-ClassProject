# Instalación de dependencias
!pip install kagglehub tensorflow matplotlib numpy scikit-learn

import kagglehub
import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

# Descargar PlantDisease desde Kaggle (dataset más liviano)
print("Descargando PlantDisease...")
path = kagglehub.dataset_download("emmarex/plantdisease")
print("Path del dataset:", path)

# Función para encontrar la carpeta principal de imágenes
def find_image_folder(base_path):
    for root, dirs, files in os.walk(base_path):
        # Buscar carpetas que contengan imágenes
        if dirs:
            print(f"Explorando: {root}")
            print(f"Subcarpetas encontradas: {dirs}")

            # Buscar carpeta que tenga subcarpetas con imágenes
            for dir_name in dirs:
                sub_path = os.path.join(root, dir_name)
                sub_dirs = []
                for sub_root, sub_dirs_list, sub_files in os.walk(sub_path):
                    if sub_dirs_list:  # Si tiene subcarpetas, probablemente son las clases
                        return sub_path
                    elif sub_files and any(f.lower().endswith(('.jpg', '.jpeg', '.png')) for f in sub_files):
                        return sub_path

            # Si no encontramos estructura clara, usar la primera carpeta con imágenes
            for dir_name in dirs:
                test_path = os.path.join(root, dir_name)
                for _, _, files in os.walk(test_path):
                    if any(f.lower().endswith(('.jpg', '.jpeg', '.png')) for f in files):
                        return test_path
                    break
    return base_path

# Encontrar la carpeta de imágenes
image_path = find_image_folder(path)
print(f"\nCarpeta de imágenes encontrada: {image_path}")

# Ver estructura detallada
print("\nAnalizando estructura del dataset...")
class_folders = []
for root, dirs, files in os.walk(image_path):
    if files and any(f.lower().endswith(('.jpg', '.jpeg', '.png')) for f in files):
        folder_name = os.path.basename(root)
        image_count = len([f for f in files if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
        class_folders.append((folder_name, image_count))
        if len(class_folders) <= 10:  # Mostrar solo las primeras 10
            print(f"Clase: {folder_name} - {image_count} imágenes")

print(f"\nTotal de clases encontradas: {len(class_folders)}")

# Configurar generadores de datos optimizados
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=10,  # Reducido para ahorrar memoria
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    brightness_range=[0.9, 1.1]
)

# Crear generadores con tamaño de imagen más pequeño
batch_size = 32  # Reducir si hay problemas de memoria
img_size = (64, 64)  # Imágenes más pequeñas para mayor velocidad

print("\nCreando generadores de datos...")
try:
    train_generator = datagen.flow_from_directory(
        image_path,
        target_size=img_size,
        batch_size=batch_size,
        subset='training',
        class_mode='categorical',
        shuffle=True
    )

    validation_generator = datagen.flow_from_directory(
        image_path,
        target_size=img_size,
        batch_size=batch_size,
        subset='validation',
        class_mode='categorical',
        shuffle=True
    )

    print("✅ Generadores creados exitosamente!")

except Exception as e:
    print(f"❌ Error creando generadores: {e}")
    print("Buscando estructura alternativa...")

    # Intentar estructura diferente
    for root, dirs, files in os.walk(path):
        if dirs and len(dirs) > 3:  # Si hay varias carpetas, intentar desde root
            image_path = root
            print(f"Intentando con: {image_path}")
            break

    train_generator = datagen.flow_from_directory(
        path,  # Intentar desde la raíz
        target_size=img_size,
        batch_size=batch_size,
        subset='training',
        class_mode='categorical'
    )

    validation_generator = datagen.flow_from_directory(
        path,
        target_size=img_size,
        batch_size=batch_size,
        subset='validation',
        class_mode='categorical'
    )

print(f"\nNúmero de clases: {len(train_generator.class_indices)}")
print(f"Clases disponibles: {list(train_generator.class_indices.keys())[:10]}...")  # Mostrar primeras 10

# Visualizar algunas imágenes
def plot_sample_images(generator):
    try:
        images, labels = next(generator)
        class_names = list(generator.class_indices.keys())

        plt.figure(figsize=(12, 8))
        for i in range(min(6, len(images))):  # Mostrar solo 6 imágenes
            plt.subplot(2, 3, i + 1)
            plt.imshow(images[i])
            class_idx = np.argmax(labels[i])
            class_name = class_names[class_idx] if class_idx < len(class_names) else f"Clase {class_idx}"
            plt.title(f'{class_name[:20]}...')  # Limitar longitud del título
            plt.axis('off')
        plt.tight_layout()
        plt.show()
    except Exception as e:
        print(f"Error mostrando imágenes: {e}")

print("\nMostrando ejemplos del dataset...")
plot_sample_images(train_generator)

# Crear modelo OPTIMIZADO para ahorrar memoria
num_classes = len(train_generator.class_indices)

print(f"\nCreando modelo para {num_classes} clases...")

model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(64, 64, 3)),
    layers.MaxPooling2D(2,2),

    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),

    layers.Conv2D(128, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),

    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),  # Menos dropout
    layers.Dense(num_classes, activation='softmax')
])

model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

print("✅ Modelo compilado exitosamente!")
model.summary()

# Configurar entrenamiento con monitoreo de memoria
steps_per_epoch = max(1, train_generator.samples // batch_size)
validation_steps = max(1, validation_generator.samples // batch_size)

print(f"\nConfiguración de entrenamiento:")
print(f"Steps por época: {steps_per_epoch}")
print(f"Validation steps: {validation_steps}")
print(f"Tamaño de lote: {batch_size}")

# Callback para evitar sobreentrenamiento y monitorear memoria
callbacks = [
    tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(factor=0.2, patience=2)
]

# Entrenar modelo con menos épocas
print("\n🚀 Iniciando entrenamiento...")
try:
    history = model.fit(
        train_generator,
        steps_per_epoch=steps_per_epoch,
        epochs=10,  # Menos épocas
        validation_data=validation_generator,
        validation_steps=validation_steps,
        callbacks=callbacks,
        verbose=1
    )

    # Evaluar modelo
    print("\n📊 Evaluando modelo...")
    test_loss, test_acc = model.evaluate(validation_generator, verbose=1)
    print(f'\n✅ Precisión en validación: {test_acc:.4f}')

    # Gráficas de entrenamiento
    plt.figure(figsize=(12,4))

    plt.subplot(1,2,1)
    plt.plot(history.history['accuracy'], label='Precisión entrenamiento', marker='o')
    plt.plot(history.history['val_accuracy'], label='Precisión validación', marker='s')
    plt.title('Precisión del modelo')
    plt.ylabel('Precisión')
    plt.xlabel('Época')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(1,2,2)
    plt.plot(history.history['loss'], label='Pérdida entrenamiento', marker='o')
    plt.plot(history.history['val_loss'], label='Pérdida validación', marker='s')
    plt.title('Pérdida del modelo')
    plt.ylabel('Pérdida')
    plt.xlabel('Época')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

    # Hacer algunas predicciones de ejemplo
    print("\n🎯 Haciendo predicciones de ejemplo...")
    test_images, test_labels = next(validation_generator)
    predictions = model.predict(test_images[:6])

    plt.figure(figsize=(12, 6))
    class_names = list(validation_generator.class_indices.keys())

    for i in range(6):
        plt.subplot(2, 3, i + 1)
        plt.imshow(test_images[i])

        true_class = class_names[np.argmax(test_labels[i])]
        pred_class = class_names[np.argmax(predictions[i])]
        confidence = np.max(predictions[i])

        color = 'green' if true_class == pred_class else 'red'
        plt.title(f'Real: {true_class[:15]}\nPred: {pred_class[:15]}\nConf: {confidence:.2f}',
                 color=color, fontsize=8)
        plt.axis('off')

    plt.tight_layout()
    plt.show()

except Exception as e:
    print(f"❌ Error durante el entrenamiento: {e}")
    print("Intentando con configuración más liviana...")

    # Configuración de emergencia ultra-liviana
    model_simple = models.Sequential([
        layers.Conv2D(16, (3,3), activation='relu', input_shape=(64, 64, 3)),
        layers.MaxPooling2D(2,2),
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dense(num_classes, activation='softmax')
    ])

    model_simple.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    history = model_simple.fit(
        train_generator,
        steps_per_epoch=5,  # Muy pocos steps
        epochs=5,
        validation_data=validation_generator,
        validation_steps=2,
        verbose=1
    )

print("\n🎉 Proceso completado!")
# ANÁLISIS COMPLETO DEL DATASET - SOLO GRÁFICOS
print("📈 GENERANDO ANÁLISIS VISUAL COMPLETO...")

# 1. DISTRIBUCIÓN DE CLASES COMPLETA
plt.figure(figsize=(20, 6))

# Gráfica 1: Distribución de clases (primeras 15)
plt.subplot(1, 3, 1)
class_counts = []
class_names = list(train_generator.class_indices.keys())[:15]  # Primeras 15 clases

for class_name in class_names:
    class_path = os.path.join(image_path, class_name)
    if os.path.exists(class_path):
        count = len([f for f in os.listdir(class_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
        class_counts.append(count)

plt.barh(class_names, class_counts, color='skyblue', alpha=0.7)
plt.title('Distribución de Clases (Primeras 15)')
plt.xlabel('Número de Imágenes')
plt.tight_layout()

# Gráfica 2: Pie chart de distribución
plt.subplot(1, 3, 2)
total_images = sum(class_counts)
plt.pie(class_counts, labels=class_names, autopct='%1.1f%%', startangle=90)
plt.title(f'Distribución de {len(class_names)} Clases\nTotal: {total_images} imágenes')
plt.axis('equal')

# Gráfica 3: Comparación Train vs Validation
plt.subplot(1, 3, 3)
train_size = train_generator.samples
val_size = validation_generator.samples
sizes = [train_size, val_size]
labels = [f'Entrenamiento\n({train_size} imágenes)', f'Validación\n({val_size} imágenes)']
colors = ['#ff9999', '#66b3ff']

plt.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
plt.title('Distribución Train vs Validation')
plt.axis('equal')

plt.tight_layout()
plt.show()
# ANÁLISIS DETALLADO DEL ENTRENAMIENTO
print("📊 ANALIZANDO RESULTADOS DEL ENTRENAMIENTO...")

plt.figure(figsize=(18, 12))

# Gráfica 1: Curvas de aprendizaje comparativas
plt.subplot(2, 3, 1)
plt.plot(history.history['accuracy'], 'b-', linewidth=3, label='Entrenamiento')
plt.plot(history.history['val_accuracy'], 'r-', linewidth=3, label='Validación')
plt.title('Evolución de la Precisión\nDurante el Entrenamiento', fontsize=14, fontweight='bold')
plt.ylabel('Precisión')
plt.xlabel('Época')
plt.legend()
plt.grid(True, alpha=0.3)
plt.ylim(0, 1)

# Gráfica 2: Curvas de pérdida
plt.subplot(2, 3, 2)
plt.plot(history.history['loss'], 'b-', linewidth=3, label='Entrenamiento')
plt.plot(history.history['val_loss'], 'r-', linewidth=3, label='Validación')
plt.title('Evolución de la Pérdida\nDurante el Entrenamiento', fontsize=14, fontweight='bold')
plt.ylabel('Pérdida')
plt.xlabel('Época')
plt.legend()
plt.grid(True, alpha=0.3)

# Gráfica 3: Tasa de aprendizaje (si está disponible)
plt.subplot(2, 3, 3)
if 'lr' in history.history:
    plt.plot(history.history['lr'], 'g-', linewidth=3, marker='o')
    plt.title('Evolución del Learning Rate', fontsize=14, fontweight='bold')
    plt.ylabel('Learning Rate')
    plt.xlabel('Época')
    plt.grid(True, alpha=0.3)
else:
    # Gráfica alternativa: Comparación de convergencia
    train_acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    gap = [val_acc[i] - train_acc[i] for i in range(len(train_acc))]

    plt.plot(gap, 'purple', linewidth=3, marker='s')
    plt.axhline(y=0, color='red', linestyle='--', alpha=0.5)
    plt.title('Brecha entre Validación y Entrenamiento', fontsize=14, fontweight='bold')
    plt.ylabel('Diferencia (Val - Train)')
    plt.xlabel('Época')
    plt.grid(True, alpha=0.3)

# Gráfica 4: Precisión final por tipo
plt.subplot(2, 3, 4)
final_train_acc = history.history['accuracy'][-1]
final_val_acc = history.history['val_accuracy'][-1]

categories = ['Entrenamiento', 'Validación']
accuracies = [final_train_acc, final_val_acc]
colors = ['blue', 'red']

bars = plt.bar(categories, accuracies, color=colors, alpha=0.7, edgecolor='black')
plt.title('Precisión Final por Conjunto', fontsize=14, fontweight='bold')
plt.ylabel('Precisión')
plt.ylim(0, 1)

# Añadir valores en las barras
for bar, acc in zip(bars, accuracies):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
             f'{acc:.4f}', ha='center', va='bottom', fontweight='bold')

plt.grid(True, alpha=0.3)

# Gráfica 5: Análisis de sobreentrenamiento
plt.subplot(2, 3, 5)
train_loss = history.history['loss']
val_loss = history.history['val_loss']

plt.plot(train_loss, 'b-', linewidth=2, label='Pérdida Entrenamiento')
plt.plot(val_loss, 'r-', linewidth=2, label='Pérdida Validación')
plt.title('Análisis de Sobreentrenamiento', fontsize=14, fontweight='bold')
plt.ylabel('Pérdida')
plt.xlabel('Época')
plt.legend()
plt.grid(True, alpha=0.3)

# Gráfica 6: Velocidad de convergencia
plt.subplot(2, 3, 6)
epochs_to_90 = next((i for i, acc in enumerate(history.history['val_accuracy']) if acc >= 0.9), len(history.history['val_accuracy']))
epochs_to_best = np.argmax(history.history['val_accuracy'])

convergence_data = [epochs_to_90, epochs_to_best]
labels = ['Épocas a 90%', 'Épocas al mejor']

plt.bar(labels, convergence_data, color=['orange', 'green'], alpha=0.7)
plt.title('Velocidad de Convergencia', fontsize=14, fontweight='bold')
plt.ylabel('Épocas')

for i, v in enumerate(convergence_data):
    plt.text(i, v + 0.1, str(v), ha='center', va='bottom', fontweight='bold')

plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
# ANÁLISIS DE PREDICCIONES Y MATRIZ DE CONFUSIÓN
print("🎯 GENERANDO ANÁLISIS DE PREDICCIONES...")

from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

# Obtener predicciones para todo el validation set
print("Obteniendo predicciones completas...")
y_true = []
y_pred = []
y_probs = []

# Recorrer el generator de validación
validation_generator.reset()
for i in range(len(validation_generator)):
    if i >= validation_steps:
        break
    batch_images, batch_labels = validation_generator[i]
    batch_predictions = model.predict(batch_images, verbose=0)

    y_true.extend(np.argmax(batch_labels, axis=1))
    y_pred.extend(np.argmax(batch_predictions, axis=1))
    y_probs.extend(np.max(batch_predictions, axis=1))

y_true = np.array(y_true)
y_pred = np.array(y_pred)
y_probs = np.array(y_probs)

# 1. MATRIZ DE CONFUSIÓN
plt.figure(figsize=(15, 12))

plt.subplot(2, 2, 1)
cm = confusion_matrix(y_true, y_pred)
class_names = list(validation_generator.class_indices.keys())

# Mostrar solo primeras 15 clases para mejor visualización
show_classes = min(15, len(class_names))
cm_subset = cm[:show_classes, :show_classes]
class_names_subset = class_names[:show_classes]

sns.heatmap(cm_subset, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names_subset,
            yticklabels=class_names_subset)
plt.title(f'Matriz de Confusión\n(Primeras {show_classes} clases)', fontsize=14, fontweight='bold')
plt.xlabel('Predicción')
plt.ylabel('Real')
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)

# 2. DISTRIBUCIÓN DE CONFIANZA
plt.subplot(2, 2, 2)
correct_mask = y_true == y_pred
correct_confidences = y_probs[correct_mask]
incorrect_confidences = y_probs[~correct_mask]

plt.hist(correct_confidences, bins=20, alpha=0.7, label='Predicciones Correctas', color='green')
plt.hist(incorrect_confidences, bins=20, alpha=0.7, label='Predicciones Incorrectas', color='red')
plt.title('Distribución de Confianza\nen las Predicciones', fontsize=14, fontweight='bold')
plt.xlabel('Confianza')
plt.ylabel('Frecuencia')
plt.legend()
plt.grid(True, alpha=0.3)

# 3. PRECISIÓN POR CLASE
plt.subplot(2, 2, 3)
class_accuracy = []
classes_to_show = min(10, len(class_names))

for class_id in range(classes_to_show):
    class_mask = y_true == class_id
    if np.sum(class_mask) > 0:
        class_acc = np.mean(y_pred[class_mask] == y_true[class_mask])
        class_accuracy.append(class_acc)
    else:
        class_accuracy.append(0)

plt.bar(range(classes_to_show), class_accuracy, color='lightgreen', alpha=0.7, edgecolor='black')
plt.title(f'Precisión por Clase\n(Primeras {classes_to_show} clases)', fontsize=14, fontweight='bold')
plt.xlabel('Clase')
plt.ylabel('Precisión')
plt.xticks(range(classes_to_show), [class_names[i] for i in range(classes_to_show)], rotation=45)
plt.grid(True, alpha=0.3)
plt.ylim(0, 1)

# 4. ANÁLISIS DE ERRORES
plt.subplot(2, 2, 4)
error_analysis = {
    'Total Muestras': len(y_true),
    'Correctas': np.sum(correct_mask),
    'Incorrectas': np.sum(~correct_mask),
    'Precisión Global': np.mean(correct_mask)
}

categories = list(error_analysis.keys())[:-1]  # Excluir precisión global
values = list(error_analysis.values())[:-1]
colors = ['lightblue', 'lightgreen', 'lightcoral']

plt.bar(categories, values, color=colors, alpha=0.7, edgecolor='black')
plt.title('Análisis de Errores', fontsize=14, fontweight='bold')
plt.ylabel('Cantidad')

# Añadir valores en las barras
for i, v in enumerate(values):
    plt.text(i, v + max(values)*0.01, str(v), ha='center', va='bottom', fontweight='bold')

plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
# RESUMEN EJECUTIVO VISUAL COMPLETO
print("🏆 GENERANDO RESUMEN EJECUTIVO VISUAL...")

# Calcular métricas finales
final_train_acc = history.history['accuracy'][-1]
final_val_acc = history.history['val_accuracy'][-1]
final_train_loss = history.history['loss'][-1]
final_val_loss = history.history['val_loss'][-1]

overall_accuracy = np.mean(y_true == y_pred)
error_rate = 1 - overall_accuracy

# Crear dashboard ejecutivo
plt.figure(figsize=(16, 10))

# 1. MÉTRICAS PRINCIPALES
plt.subplot(2, 3, 1)
metrics = ['Precisión\nTrain', 'Precisión\nVal', 'Precisión\nGlobal']
values = [final_train_acc, final_val_acc, overall_accuracy]
colors = ['#2E8B57', '#4169E1', '#FF6347']

bars = plt.bar(metrics, values, color=colors, alpha=0.8, edgecolor='black')
plt.title('MÉTRICAS PRINCIPALES', fontsize=16, fontweight='bold', pad=20)
plt.ylim(0, 1)
plt.grid(True, alpha=0.3)

# Añadir valores
for bar, value in zip(bars, values):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
             f'{value:.3f}', ha='center', va='bottom', fontweight='bold', fontsize=12)

# 2. ANÁLISIS DE PÉRDIDAS
plt.subplot(2, 3, 2)
loss_metrics = ['Pérdida Train', 'Pérdida Val']
loss_values = [final_train_loss, final_val_loss]
colors_loss = ['#FFA500', '#8B4513']

plt.bar(loss_metrics, loss_values, color=colors_loss, alpha=0.8, edgecolor='black')
plt.title('ANÁLISIS DE PÉRDIDAS', fontsize=16, fontweight='bold', pad=20)
plt.grid(True, alpha=0.3)

# 3. DISTRIBUCIÓN DE RESULTADOS
plt.subplot(2, 3, 3)
results = ['Correctas', 'Incorrectas']
counts = [np.sum(correct_mask), np.sum(~correct_mask)]
colors_results = ['#32CD32', '#DC143C']
explode = (0.1, 0)

plt.pie(counts, labels=results, colors=colors_results, explode=explode,
        autopct='%1.1f%%', startangle=90, shadow=True)
plt.title('DISTRIBUCIÓN DE RESULTADOS', fontsize=16, fontweight='bold', pad=20)

# 4. EVOLUCIÓN COMPARATIVA
plt.subplot(2, 3, 4)
epochs = range(1, len(history.history['accuracy']) + 1)
plt.plot(epochs, history.history['accuracy'], 'o-', color='#2E8B57', linewidth=3,
         markersize=8, label='Train Accuracy')
plt.plot(epochs, history.history['val_accuracy'], 's-', color='#4169E1', linewidth=3,
         markersize=8, label='Val Accuracy')
plt.title('EVOLUCIÓN DE PRECISIÓN', fontsize=16, fontweight='bold', pad=20)
plt.xlabel('Época')
plt.ylabel('Precisión')
plt.legend()
plt.grid(True, alpha=0.3)

# 5. ANÁLISIS DE CONFIANZA
plt.subplot(2, 3, 5)
confidence_ranges = ['0.0-0.5', '0.5-0.7', '0.7-0.9', '0.9-1.0']
correct_bins = [np.sum((correct_confidences >= i*0.5) & (correct_confidences < (i+1)*0.5))
                for i in range(4)]
incorrect_bins = [np.sum((incorrect_confidences >= i*0.5) & (incorrect_confidences < (i+1)*0.5))
                  for i in range(4)]

x = np.arange(len(confidence_ranges))
width = 0.35

plt.bar(x - width/2, correct_bins, width, label='Correctas', color='#32CD32', alpha=0.8)
plt.bar(x + width/2, incorrect_bins, width, label='Incorrectas', color='#DC143C', alpha=0.8)

plt.title('CONFIANZA POR RANGO', fontsize=16, fontweight='bold', pad=20)
plt.xlabel('Rango de Confianza')
plt.ylabel('Cantidad')
plt.xticks(x, confidence_ranges)
plt.legend()
plt.grid(True, alpha=0.3)

# 6. EVALUACIÓN CUALITATIVA
plt.subplot(2, 3, 6)
plt.axis('off')

if overall_accuracy > 0.85:
    evaluation = "✅ EXCELENTE"
    color = 'green'
    recommendation = "Modelo con rendimiento\nóptimo"
elif overall_accuracy > 0.75:
    evaluation = "✅ BUENO"
    color = 'limegreen'
    recommendation = "Rendimiento satisfactorio"
elif overall_accuracy > 0.60:
    evaluation = "⚠️  ACEPTABLE"
    color = 'orange'
    recommendation = "Mejoras posibles"
else:
    evaluation = "❌ MEJORABLE"
    color = 'red'
    recommendation = "Revisar modelo y datos"

plt.text(0.5, 0.7, evaluation, fontsize=24, fontweight='bold',
         ha='center', va='center', color=color)
plt.text(0.5, 0.5, f'Precisión: {overall_accuracy:.3f}', fontsize=16,
         ha='center', va='center')
plt.text(0.5, 0.3, recommendation, fontsize=12,
         ha='center', va='center', style='italic')
plt.text(0.5, 0.1, f'Clases: {num_classes}\nMuestras: {len(y_true)}',
         fontsize=10, ha='center', va='center')

plt.title('EVALUACIÓN FINAL', fontsize=16, fontweight='bold', pad=20)

plt.tight_layout()
plt.show()

print(f"\n🎉 ANÁLISIS VISUAL COMPLETADO!")
print(f"📊 Precisión Global: {overall_accuracy:.4f}")
print(f"📈 Mejor Época: {np.argmax(history.history['val_accuracy']) + 1}")
print(f"🏆 Mejor Precisión: {np.max(history.history['val_accuracy']):.4f}")