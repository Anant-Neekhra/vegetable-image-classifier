import os
import cv2
import numpy as np
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import pickle

# Dataset path
DATA_PATH = "../data/vegetable/train"

IMG_SIZE = 32

data = []
labels = []

categories = os.listdir(DATA_PATH)

print("Loading images...")

for category in categories:
    path = os.path.join(DATA_PATH, category)

    images = os.listdir(path)

    for img in tqdm(images, desc=f"Processing {category}"):
        try:
            img_path = os.path.join(path, img)
            image = cv2.imread(img_path)
            image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))

            data.append(image)
            labels.append(category)

        except:
            pass

print("Converting to numpy...")

data = np.array(data)
labels = np.array(labels)

# Flatten
data = data.reshape(len(data), -1)

# Normalize
data = data / 255.0

print("Splitting data...")

X_train, X_test, y_train, y_test = train_test_split(
    data, labels, test_size=0.2, random_state=42
)

print("Training RandomForest model...")

model = RandomForestClassifier(n_estimators=50, n_jobs=-1)
model.fit(X_train, y_train)

print("Predicting...")

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))

# Save model
with open("../models/ml_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model saved successfully!")