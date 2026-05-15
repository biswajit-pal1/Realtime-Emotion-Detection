import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import pickle

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

from keras.utils import to_categorical
from keras.models import Sequential
from keras.optimizers import Adam
from keras.layers import Dense, Conv2D, MaxPooling2D, Flatten

# ==============================
# Dataset Path
# ==============================
img_dir = "dataset/Emotion"

# ==============================
# Lists for images and labels
# ==============================
images = []
labels = []

# ==============================
# Image Preprocessing
# ==============================
for emotion_folder in os.listdir(img_dir):

    folder_path = os.path.join(img_dir, emotion_folder)

    for image_name in os.listdir(folder_path):

        img_path = os.path.join(folder_path, image_name)

        img = cv2.imread(img_path)

        if img is None:
            continue

        # Convert to grayscale
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Resize image
        img = cv2.resize(img, (48, 48))

        images.append(img)

        # Taking only first word as label
        labels.append(emotion_folder.split(' ')[0])

    print(emotion_folder, "---> Completed")

# ==============================
# Convert to NumPy Arrays
# ==============================
images = np.array(images)
labels = np.array(labels)

print("Images Shape:", images.shape)
print("Labels Shape:", labels.shape)

# ==============================
# Show Sample Image
# ==============================
plt.imshow(images[0], cmap='gray')
plt.title(labels[0])
plt.show()

# ==============================
# Save Preprocessed Data
# ==============================
os.makedirs("data", exist_ok=True)

with open("data/images.p", "wb") as f:
    pickle.dump(images, f)

with open("data/labels.p", "wb") as f:
    pickle.dump(labels, f)

# ==============================
# Label Encoding
# ==============================
le = LabelEncoder()

labels = le.fit_transform(labels)

print("\nEncoded Labels:")
for label, value in zip(le.classes_, le.transform(le.classes_)):
    print(f"{label} : {value}")

# ==============================
# Normalize Images
# ==============================
images = images / 255.0

# Reshape for CNN
images = images.reshape(-1, 48, 48, 1)

# One Hot Encoding
labels = to_categorical(labels)

# ==============================
# Train Test Split
# ==============================
xtrain, xtest, ytrain, ytest = train_test_split(
    images,
    labels,
    test_size=0.1,
    random_state=42
)

print("\nTraining Shape:", xtrain.shape)
print("Testing Shape:", xtest.shape)

# ==============================
# CNN Model
# ==============================
model = Sequential()

# First Convolution Layer
model.add(
    Conv2D(
        40,
        (3, 3),
        activation='relu',
        input_shape=(48, 48, 1)
    )
)

model.add(MaxPooling2D(pool_size=(2, 2)))

# Second Convolution Layer
model.add(Conv2D(64, (3, 3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))

# Third Convolution Layer
model.add(Conv2D(132, (3, 3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))

# Flatten Layer
model.add(Flatten())

# Hidden Layer
model.add(Dense(256, activation='relu'))

# Output Layer
model.add(Dense(5, activation='softmax'))

# ==============================
# Compile Model
# ==============================
model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# ==============================
# Model Summary
# ==============================
model.summary()

# ==============================
# Train Model
# ==============================
history = model.fit(
    xtrain,
    ytrain,
    epochs=20,
    validation_data=(xtest, ytest)
)

# ==============================
# Save Model
# ==============================
os.makedirs("model", exist_ok=True)

model.save("model/emotion_detection_model.h5")

print("\nModel Saved Successfully!")

# ==============================
# Plot Accuracy Graph
# ==============================
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])

plt.title("Model Accuracy")
plt.ylabel("Accuracy")
plt.xlabel("Epoch")

plt.legend(['Train', 'Validation'])

plt.show()