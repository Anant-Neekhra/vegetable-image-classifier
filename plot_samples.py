import os
import matplotlib.pyplot as plt
from PIL import Image
import random

# Dataset path
DATASET_PATH = "data/vegetable/train"

# Get all classes
classes = os.listdir(DATASET_PATH)

# Number of images to display
num_images = 9

plt.figure(figsize=(10,10))

for i in range(num_images):
    # Pick random class
    class_name = random.choice(classes)
    class_path = os.path.join(DATASET_PATH, class_name)

    # Pick random image from class
    img_name = random.choice(os.listdir(class_path))
    img_path = os.path.join(class_path, img_name)

    # Load image
    img = Image.open(img_path)

    # Plot
    plt.subplot(3,3,i+1)
    plt.imshow(img)
    plt.title(class_name)
    plt.axis("off")

plt.suptitle("Sample Images from Dataset", fontsize=16)
plt.tight_layout()

# Save figure (VERY IMPORTANT FOR REPORT)
plt.savefig("sample_images.png")

# Show plot
plt.show()