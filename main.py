import os, shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf

from sklearn.utils import class_weight
from sklearn.metrics import classification_report, roc_auc_score, roc_curve, auc, precision_recall_curve, confusion_matrix, ConfusionMatrixDisplay, multilabel_confusion_matrix
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB4
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, LearningRateScheduler
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical

# =================== PATHS ===================
metadata_path = "HAM10000_metadata.csv"
image_folder = "Skin Cancer"
destination_root = "Categories"
os.makedirs(destination_root, exist_ok=True)

# =================== ORGANIZE IMAGES ===================
metadata = pd.read_csv(metadata_path)
for filename in os.listdir(image_folder):
    if filename.lower().endswith(('.jpg', '.png', '.jpeg')):
        image_name = os.path.splitext(filename)[0]
        row = metadata[metadata["image_id"] == image_name]
        if not row.empty:
            label = row.iloc[0]['dx']
            dest_folder = os.path.join(destination_root, label)
            os.makedirs(dest_folder, exist_ok=True)
            shutil.copy(os.path.join(image_folder, filename), os.path.join(dest_folder, filename))

# =================== PARAMETERS ===================
img_size = 380
batch_size = 32
input_shape = (img_size, img_size, 3)
epochs = 60

# =================== DATA GENERATOR ===================
datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=30,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.2,
    brightness_range=[0.9, 1.1],
    horizontal_flip=True,
    fill_mode='nearest',
    validation_split=0.2
)

train_gen = datagen.flow_from_directory(
    destination_root,
    target_size=(img_size, img_size),
    batch_size=batch_size,
    class_mode='categorical',
    shuffle=True,
    subset='training'
)

val_gen = datagen.flow_from_directory(
    destination_root,
    target_size=(img_size, img_size),
    batch_size=batch_size,
    class_mode='categorical',
    shuffle=False,
    subset='validation'
)

# =================== CLASS WEIGHTS ===================
weights = class_weight.compute_class_weight(
    class_weight='balanced',
    classes=np.unique(train_gen.classes),
    y=train_gen.classes
)
class_weights = dict(enumerate(weights))

# =================== MODEL ===================
base_model = EfficientNetB4(include_top=False, weights='imagenet', input_shape=input_shape)
x = GlobalAveragePooling2D()(base_model.output)
x = Dropout(0.3)(x)
output = Dense(train_gen.num_classes, activation='softmax')(x)
model = Model(inputs=base_model.input, outputs=output)

for layer in base_model.layers[-40:]:
    layer.trainable = True

# =================== COMPILE ===================
model.compile(
    optimizer=Adam(learning_rate=1e-4),
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
    metrics=['accuracy']
)

# =================== COSINE LR SCHEDULER ===================
def cosine_decay(epoch, initial_lr=1e-4, total_epochs=epochs, min_lr=1e-6):
    cosine = initial_lr * 0.5 * (1 + np.cos(np.pi * epoch / total_epochs))
    return max(cosine, min_lr)

callbacks = [
    EarlyStopping(monitor='val_accuracy', patience=8, restore_best_weights=True),
    ModelCheckpoint("best_model.h5", monitor="val_accuracy", save_best_only=True),
    LearningRateScheduler(lambda epoch: cosine_decay(epoch))
]

# =================== TRAIN ===================
history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=epochs,
    class_weight=class_weights,
    callbacks=callbacks
)

# =================== EVALUATE ===================
model.load_weights("best_model.h5")
loss, acc = model.evaluate(val_gen)
print(f"\n✅ Final Validation Accuracy: {acc * 100:.2f}%")

# =================== TTA ===================
def tta_predict(model, generator, steps=5):
    preds = []
    for _ in range(steps):
        generator.reset()
        preds.append(model.predict(generator, verbose=0))
    return np.mean(preds, axis=0)

tta_preds = tta_predict(model, val_gen)
tta_labels = val_gen.classes
tta_pred_labels = np.argmax(tta_preds, axis=1)
tta_acc = np.mean(tta_pred_labels == tta_labels)
print(f"\n🔁 TTA Accuracy: {tta_acc * 100:.2f}%")

# =================== METRICS (MACRO) ===================
y_true = tta_labels
y_pred = tta_pred_labels
y_pred_proba = tta_preds
y_true_categorical = to_categorical(y_true, num_classes=train_gen.num_classes)

target_names = list(train_gen.class_indices.keys())
report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
precision = report['macro avg']['precision'] * 100
recall = report['macro avg']['recall'] * 100
f1 = report['macro avg']['f1-score'] * 100
roc_auc = roc_auc_score(y_true_categorical, y_pred_proba, average='macro') * 100

print(f"\n📊 Macro Precision: {precision:.2f}%")
print(f"📊 Macro Recall: {recall:.2f}%")
print(f"📊 Macro F1-Score: {f1:.2f}%")
print(f"📊 ROC-AUC Score (macro): {roc_auc:.2f}%")

# =================== CLASS-WISE REPORT ===================
full_report = classification_report(
    y_true, y_pred, target_names=target_names, digits=2, zero_division=0
)
print("\n📊 Class-wise Classification Report:\n")
print(full_report)

# =================== PLOTS ===================
# Accuracy
plt.figure(figsize=(8, 5))
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Training vs Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# Loss
plt.figure(figsize=(8, 5))
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Training vs Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# ROC Curve
fpr, tpr, roc_auc = {}, {}, {}
for i in range(len(target_names)):
    fpr[i], tpr[i], _ = roc_curve(y_true_categorical[:, i], y_pred_proba[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])

plt.figure(figsize=(8, 6))
for i in range(len(target_names)):
    plt.plot(fpr[i], tpr[i], label=f'{target_names[i]} (AUC = {roc_auc[i]:.2f})')
plt.plot([0, 1], [0, 1], 'k--')
plt.title('ROC Curve (TTA)')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend(loc='lower right')
plt.grid(True)
plt.tight_layout()
plt.show()

# Precision-Recall Curve
plt.figure(figsize=(8, 6))
for i in range(len(target_names)):
    precision_i, recall_i, _ = precision_recall_curve(y_true_categorical[:, i], y_pred_proba[:, i])
    plt.plot(recall_i, precision_i, label=f'{target_names[i]}')
plt.title('Precision-Recall Curve (TTA)')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)
fig, ax = plt.subplots(figsize=(8, 6))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=target_names)
disp.plot(ax=ax, cmap='Blues', values_format='d')
plt.title("Confusion Matrix")
plt.grid(False)
plt.tight_layout()
plt.show()

# Confusion Matrix Heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='YlGnBu', xticklabels=target_names, yticklabels=target_names)
plt.title("Confusion Matrix Heatmap")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.tight_layout()
plt.show()

# =================== CLASS-WISE ROC-AUC & ACCURACY ===================
print("\n📌 Class-wise ROC-AUC and Accuracy:\n")
class_roc_aucs = []
class_accuracies = []

for i, class_name in enumerate(target_names):
    auc_score = roc_auc[i] * 100
    class_roc_aucs.append(auc_score)

    true_indices = np.where(y_true == i)[0]
    correct_predictions = np.sum(y_pred[true_indices] == y_true[true_indices])
    class_acc = (correct_predictions / len(true_indices)) * 100
    class_accuracies.append(class_acc)

    print(f"🔹 {class_name:<15} | Accuracy: {class_acc:.2f}% | ROC-AUC: {auc_score:.2f}%")

# ROC-AUC Bar Chart
plt.figure(figsize=(8, 6))
sns.barplot(x=class_roc_aucs, y=target_names, palette='coolwarm')
plt.xlabel("ROC-AUC (%)")
plt.title("Class-wise ROC-AUC Scores")
plt.xlim(0, 100)
plt.grid(True, axis='x')
plt.tight_layout()
plt.show()

# =================== CLASS-WISE CONFUSION MATRIX HEATMAPS ===================
print("\n📌 Class-wise Confusion Matrix Heatmaps:\n")
mcm = multilabel_confusion_matrix(y_true, y_pred, labels=np.arange(len(target_names)))

for i, class_name in enumerate(target_names):
    cm_i = mcm[i]
    plt.figure(figsize=(4, 3))
    sns.heatmap(cm_i, annot=True, fmt='d', cmap='Oranges', cbar=False,
                xticklabels=['Pred: No', 'Pred: Yes'],
                yticklabels=['Actual: No', 'Actual: Yes'])
    plt.title(f"Confusion Matrix for Class: {class_name}")
    plt.tight_layout()
    plt.show()