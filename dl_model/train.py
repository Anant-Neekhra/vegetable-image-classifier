import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from model import create_model
from data_loader import train_data, val_data
import tensorflow as tf
print(tf.config.list_physical_devices('GPU'))

model = create_model()

model.summary()

history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=10
)

model.save("../models/dl_model.h5")

print("Model trained and saved!")