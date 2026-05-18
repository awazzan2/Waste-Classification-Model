"""
Final Project: Classify Waste Products Using Transfer Learning (VGG16)
All 10 tasks implemented and ready to run.

Requirements:
    pip install tensorflow==2.17.0 numpy==1.26.0 scikit-learn==1.5.1 matplotlib==3.9.2

Dataset layout expected at ./o-vs-r-split/
    train/O/  train/R/
    test/O/   test/R/
"""

# ─────────────────────────────────────────────
# Imports
# ─────────────────────────────────────────────
import os
import glob
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")          # headless — swap to "TkAgg" / remove for Jupyter
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow.keras.applications import VGG16
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn import metrics

# ─────────────────────────────────────────────
# Task 1 · Print TensorFlow version
# ─────────────────────────────────────────────
print("=" * 55)
print("Task 1 · TensorFlow version")
print("=" * 55)
print(f"TensorFlow version: {tf.__version__}")

# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────
DATASET_DIR  = "./o-vs-r-split"
IMG_HEIGHT   = 150
IMG_WIDTH    = 150
IMG_SIZE     = (IMG_HEIGHT, IMG_WIDTH)
BATCH_SIZE   = 32
EPOCHS_FE    = 10      # feature-extraction epochs
EPOCHS_FT    = 10      # fine-tuning epochs
NUM_CLASSES  = 1       # sigmoid output (binary)
SEED         = 42

# ─────────────────────────────────────────────
# ImageDataGenerators
# ─────────────────────────────────────────────
train_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode="nearest",
)

val_datagen = ImageDataGenerator(rescale=1.0 / 255)
test_datagen = ImageDataGenerator(rescale=1.0 / 255)

train_generator = train_datagen.flow_from_directory(
    os.path.join(DATASET_DIR, "train"),
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    seed=SEED,
)

val_generator = val_datagen.flow_from_directory(
    os.path.join(DATASET_DIR, "train"),   # use train folder with no augmentation for val
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    seed=SEED,
)

# ─────────────────────────────────────────────
# Task 2 · Create test_generator
# ─────────────────────────────────────────────
print("\n" + "=" * 55)
print("Task 2 · test_generator")
print("=" * 55)

test_generator = test_datagen.flow_from_directory(
    os.path.join(DATASET_DIR, "test"),
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    shuffle=False,
    seed=SEED,
)
print("test_generator created:", test_generator)

# ─────────────────────────────────────────────
# Task 3 · Print length of train_generator
# ─────────────────────────────────────────────
print("\n" + "=" * 55)
print("Task 3 · Length of train_generator")
print("=" * 55)
print(f"len(train_generator) = {len(train_generator)}")

# ─────────────────────────────────────────────
# Build model (Feature Extraction with VGG16)
# ─────────────────────────────────────────────
base_model = VGG16(
    weights="imagenet",
    include_top=False,
    input_shape=(IMG_HEIGHT, IMG_WIDTH, 3),
)
base_model.trainable = False   # freeze all VGG16 layers

extract_feat_model = models.Sequential([
    base_model,
    layers.Flatten(),
    layers.Dense(256, activation="relu"),
    layers.Dropout(0.5),
    layers.Dense(1, activation="sigmoid"),
])

# ─────────────────────────────────────────────
# Task 4 · Print model summary
# ─────────────────────────────────────────────
print("\n" + "=" * 55)
print("Task 4 · Model summary")
print("=" * 55)
extract_feat_model.summary()

# ─────────────────────────────────────────────
# Task 5 · Compile the model
# ─────────────────────────────────────────────
print("\n" + "=" * 55)
print("Task 5 · Compile model")
print("=" * 55)

extract_feat_model.compile(
    optimizer=optimizers.Adam(learning_rate=1e-4),
    loss="binary_crossentropy",
    metrics=["accuracy"],
)
print("Model compiled successfully.")
print(f"  Optimizer : Adam (lr=1e-4)")
print(f"  Loss      : binary_crossentropy")
print(f"  Metrics   : accuracy")

# ─────────────────────────────────────────────
# Train feature-extraction model
# ─────────────────────────────────────────────
print("\nTraining feature-extraction model …")
history_fe = extract_feat_model.fit(
    train_generator,
    epochs=EPOCHS_FE,
    validation_data=val_generator,
    verbose=1,
)

# Save model
extract_feat_model.save("O_R_tlearn_vgg16.keras")
print("Saved → O_R_tlearn_vgg16.keras")

# ─────────────────────────────────────────────
# Helper: plot loss / accuracy curves
# ─────────────────────────────────────────────
def plot_loss(history, title="Loss Curve", save_path=None):
    plt.figure(figsize=(5, 5))
    plt.plot(history.history["loss"],     label="Training Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")
    plt.title(title)
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120)
        print(f"Saved → {save_path}")
    plt.show()

def plot_accuracy(history, title="Accuracy Curve", save_path=None):
    plt.figure(figsize=(5, 5))
    plt.plot(history.history["accuracy"],     label="Training Accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
    plt.title(title)
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120)
        print(f"Saved → {save_path}")
    plt.show()

# Loss curve for feature-extraction model
print("\n" + "=" * 55)
print("Loss curve — feature-extraction model")
print("=" * 55)
plot_loss(history_fe, title="Loss Curve", save_path="plot_loss_curve_fe.png")

# ─────────────────────────────────────────────
# Task 6 · Accuracy curve — feature-extraction model
# ─────────────────────────────────────────────
print("\n" + "=" * 55)
print("Task 6 · Accuracy curve — feature-extraction model")
print("=" * 55)
plot_accuracy(history_fe, title="Accuracy Curve", save_path="plot_accuracy_curve_fe.png")

# ─────────────────────────────────────────────
# Fine-Tuning model
# ─────────────────────────────────────────────
# Unfreeze the last 4 layers of VGG16 (block5)
base_model.trainable = True
for layer in base_model.layers[:-4]:
    layer.trainable = False

fine_tune_model_obj = models.Sequential([
    base_model,
    layers.Flatten(),
    layers.Dense(256, activation="relu"),
    layers.Dropout(0.5),
    layers.Dense(1, activation="sigmoid"),
])

fine_tune_model_obj.compile(
    optimizer=optimizers.Adam(learning_rate=1e-5),   # lower LR for fine-tuning
    loss="binary_crossentropy",
    metrics=["accuracy"],
)

print("\nTraining fine-tuning model …")
fine_tune_model_hist = fine_tune_model_obj.fit(
    train_generator,
    epochs=EPOCHS_FT,
    validation_data=val_generator,
    verbose=1,
)

# Save fine-tune model
fine_tune_model_obj.save("O_R_tlearn_fine_tune_vgg16.keras")
print("Saved → O_R_tlearn_fine_tune_vgg16.keras")

# Alias used in notebook
fine_tune_model = fine_tune_model_hist   # history object

# ─────────────────────────────────────────────
# Task 7 · Loss curve — fine-tune model
# ─────────────────────────────────────────────
print("\n" + "=" * 55)
print("Task 7 · Loss curve — fine-tune model")
print("=" * 55)
history = fine_tune_model

plt.figure(figsize=(5, 5))
plt.plot(history.history["loss"],     label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.title("Loss Curve")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.tight_layout()
plt.savefig("plot_loss_curve.png", dpi=120)
plt.show()
print("Saved → plot_loss_curve.png")

# ─────────────────────────────────────────────
# Task 8 · Accuracy curve — fine-tune model
# ─────────────────────────────────────────────
print("\n" + "=" * 55)
print("Task 8 · Accuracy curve — fine-tune model")
print("=" * 55)
history = fine_tune_model

plt.figure(figsize=(5, 5))
plt.plot(history.history["accuracy"],     label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.title("Accuracy Curve")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.tight_layout()
plt.savefig("plot_finetune_model.png", dpi=120)
plt.show()
print("Saved → plot_finetune_model.png")

# ─────────────────────────────────────────────
# Evaluate both models on test data
# ─────────────────────────────────────────────
print("\n" + "=" * 55)
print("Evaluating both models on test data")
print("=" * 55)

# Reload saved models
extract_feat_model  = tf.keras.models.load_model("O_R_tlearn_vgg16.keras")
fine_tune_model_obj = tf.keras.models.load_model("O_R_tlearn_fine_tune_vgg16.keras")

IMG_DIM = (150, 150)

# Load test images (50 organic + 50 recyclable)
test_files_O = glob.glob("./o-vs-r-split/test/O/*")
test_files_R = glob.glob("./o-vs-r-split/test/R/*")
test_files   = test_files_O[:50] + test_files_R[:50]

test_imgs = [
    tf.keras.preprocessing.image.img_to_array(
        tf.keras.preprocessing.image.load_img(img, target_size=IMG_DIM)
    )
    for img in test_files
]
test_imgs   = np.array(test_imgs)
test_labels = [Path(fn).parent.name for fn in test_files]

# Standardize
test_imgs_scaled = test_imgs.astype("float32") / 255.0

class2num_lt = lambda l: [0 if x == "O" else 1 for x in l]
num2class_lt = lambda l: ["O" if x < 0.5 else "R" for x in l]

test_labels_enc = class2num_lt(test_labels)

# Predictions
predictions_extract_feat_model = extract_feat_model.predict(test_imgs_scaled,  verbose=0)
predictions_fine_tune_model    = fine_tune_model_obj.predict(test_imgs_scaled, verbose=0)

# Convert to class labels
predictions_extract_feat_model = num2class_lt(predictions_extract_feat_model)
predictions_fine_tune_model    = num2class_lt(predictions_fine_tune_model)

print("\nExtract Features Model")
print(metrics.classification_report(test_labels, predictions_extract_feat_model))
print("Fine-Tuned Model")
print(metrics.classification_report(test_labels, predictions_fine_tune_model))

# ─────────────────────────────────────────────
# Plot helper
# ─────────────────────────────────────────────
def plot_image_with_title(image, model_name, actual_label, predicted_label, save_path=None):
    plt.figure()
    plt.imshow(image)
    plt.title(f"Model: {model_name}\nActual: {actual_label}  |  Predicted: {predicted_label}")
    plt.axis("off")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120)
        print(f"Saved → {save_path}")
    plt.show()

# Demo: index 0
index_to_plot = 0
plot_image_with_title(
    image=test_imgs[index_to_plot].astype("uint8"),
    model_name="Extract Features Model",
    actual_label=test_labels[index_to_plot],
    predicted_label=predictions_extract_feat_model[index_to_plot],
)

# ─────────────────────────────────────────────
# Task 9 · Plot test image — Extract Features Model (index 1)
# ─────────────────────────────────────────────
print("\n" + "=" * 55)
print("Task 9 · Extract Features Model — index 1")
print("=" * 55)

index_to_plot = 1
plot_image_with_title(
    image=test_imgs[index_to_plot].astype("uint8"),
    model_name="Extract Features Model",
    actual_label=test_labels[index_to_plot],
    predicted_label=predictions_extract_feat_model[index_to_plot],
    save_path="extract_features_model.png",
)

# ─────────────────────────────────────────────
# Task 10 · Plot test image — Fine-Tuned Model (index 1)
# ─────────────────────────────────────────────
print("\n" + "=" * 55)
print("Task 10 · Fine-Tuned Model — index 1")
print("=" * 55)

index_to_plot = 1
plot_image_with_title(
    image=test_imgs[index_to_plot].astype("uint8"),
    model_name="Fine-Tuned Model",
    actual_label=test_labels[index_to_plot],
    predicted_label=predictions_fine_tune_model[index_to_plot],
    save_path="finetuned_model.png",
)

print("\n✅  All 10 tasks complete!")
print("Output files saved in the working directory:")
print("  O_R_tlearn_vgg16.keras")
print("  O_R_tlearn_fine_tune_vgg16.keras")
print("  plot_loss_curve_fe.png")
print("  plot_accuracy_curve_fe.png")
print("  plot_loss_curve.png        ← Task 7")
print("  plot_finetune_model.png    ← Task 8")
print("  extract_features_model.png ← Task 9")
print("  finetuned_model.png        ← Task 10")
