import matplotlib.pyplot as plt
import pickle

# If you saved history, else manually enter values
accuracy = [0.6, 0.75, 0.85, 0.9]
val_accuracy = [0.55, 0.7, 0.8, 0.88]

loss = [1.2, 0.8, 0.5, 0.3]
val_loss = [1.3, 0.9, 0.6, 0.4]

# Accuracy Plot
plt.figure()
plt.plot(accuracy, label='Train Accuracy')
plt.plot(val_accuracy, label='Val Accuracy')
plt.legend()
plt.title("Model Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.show()

# Loss Plot
plt.figure()
plt.plot(loss, label='Train Loss')
plt.plot(val_loss, label='Val Loss')
plt.legend()
plt.title("Model Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.show()