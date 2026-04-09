import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Get absolute path of project root
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Build correct dataset path
TRAIN_DIR = os.path.join(BASE_DIR, "data", "vegetable", "train")
VAL_DIR = os.path.join(BASE_DIR, "data", "vegetable", "validation")

IMG_SIZE = (224, 224)
BATCH_SIZE = 32

train_datagen = ImageDataGenerator(rescale=1./255)
val_datagen = ImageDataGenerator(rescale=1./255)

train_data = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

val_data = val_datagen.flow_from_directory(
    VAL_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)