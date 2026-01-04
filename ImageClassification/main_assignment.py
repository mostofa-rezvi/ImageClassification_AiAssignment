import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix

# ==========================================
# 1. CONFIGURATION
# ==========================================
# UPDATE THIS PATH to point to your folder containing class subfolders
DATASET_DIR = "dataset"

IMG_HEIGHT = 150
IMG_WIDTH = 150
BATCH_SIZE = 32
EPOCHS = 10  # Keep low (10-15) for testing, increase for final result
LEARNING_RATE = 0.001

# ==========================================
# 2. DATA LOADING & SPLITTING
# ==========================================
print("--- Loading Data ---")

# We use Data Augmentation for training to prevent overfitting
# We use validation_split to create the 80/20 split automatically
datagen = ImageDataGenerator(
    rescale=1.0 / 255,  # Normalize pixel values
    validation_split=0.2,  # 20% for testing
    rotation_range=20,  # Optional: Data Augmentation
    horizontal_flip=True,
)

# Training Set (80%)
train_generator = datagen.flow_from_directory(
    DATASET_DIR,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="training",
    shuffle=True,
)

# Test/Validation Set (20%)
test_generator = datagen.flow_from_directory(
    DATASET_DIR,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation",
    shuffle=False,  # Important: Do not shuffle test data for evaluation metrics
)

num_classes = train_generator.num_classes
class_names = list(train_generator.class_indices.keys())
print(f"Classes found: {class_names}")


# ==========================================
# 3. MODEL BUILDER FUNCTION
# ==========================================
def build_custom_cnn(depth, kernel_size, activation):
    """
    Creates a CNN model based on parameters to allow experimental comparison.
    """
    model = models.Sequential()
    model.add(layers.Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3)))

    # Convolutional Blocks
    for i in range(depth):
        # Filters increase: 32 -> 64 -> 128
        filters = 32 * (2**i)

        model.add(layers.Conv2D(filters, kernel_size, padding="same"))
        model.add(layers.Activation(activation))
        model.add(layers.MaxPooling2D((2, 2)))

    # Fully Connected Layers
    model.add(layers.Flatten())
    model.add(layers.Dense(128, activation=activation))
    model.add(layers.Dropout(0.5))  # Regularization to reduce overfitting
    model.add(layers.Dense(num_classes, activation="softmax"))

    # Compile
    model.compile(
        optimizer=optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ==========================================
# 4. EXPERIMENTAL LOOP
# ==========================================
# We define 3 experiments to satisfy the assignment requirement
experiments = [
    {"name": "Baseline", "depth": 3, "kernel": (3, 3), "act": "relu"},
    {"name": "Larger Kernel", "depth": 3, "kernel": (5, 5), "act": "relu"},
    {"name": "Tanh Activation", "depth": 3, "kernel": (3, 3), "act": "tanh"},
]

results = {}  # To store history and scores

for exp in experiments:
    print(f"\n\nRunning Experiment: {exp['name']}...")
    print(
        f"Config: Depth={exp['depth']}, Kernel={exp['kernel']}, Activation={exp['act']}"
    )

    # Build Model
    model = build_custom_cnn(exp["depth"], exp["kernel"], exp["act"])

    # Train
    history = model.fit(
        train_generator, epochs=EPOCHS, validation_data=test_generator, verbose=1
    )

    # Evaluate
    print(f"Evaluating {exp['name']}...")
    test_loss, test_acc = model.evaluate(test_generator)

    # Generate Detailed Report (Precision/Recall)
    predictions = model.predict(test_generator)
    pred_classes = np.argmax(predictions, axis=1)
    true_classes = test_generator.classes

    report = classification_report(true_classes, pred_classes, target_names=class_names)
    print(report)

    # Save results
    results[exp["name"]] = {
        "accuracy": test_acc,
        "history": history.history,
        "report": report,
    }

# ==========================================
# 5. VISUALIZATION & COMPARISON
# ==========================================
print("\n--- Final Comparative Analysis ---")

# Plot Accuracy Comparison
plt.figure(figsize=(10, 6))
for name, data in results.items():
    plt.plot(
        data["history"]["val_accuracy"], label=f"{name} (Acc: {data['accuracy']:.2f})"
    )

plt.title("Model Comparison: Validation Accuracy per Epoch")
plt.xlabel("Epochs")
plt.ylabel("Validation Accuracy")
plt.legend()
plt.grid(True)
plt.savefig("comparison_chart.png")  # Saves the chart to your folder
print("Comparison chart saved as 'comparison_chart.png'")
plt.show()

# Print Summary Table
print(f"{'Experiment':<20} | {'Test Accuracy':<15}")
print("-" * 40)
for name, data in results.items():
    print(f"{name:<20} | {data['accuracy']:.2%}")
