import matplotlib.pyplot as plt

models = ['ML Model', 'DL Model']
accuracy = [0.85, 0.92]

plt.bar(models, accuracy)
plt.title("Model Comparison")
plt.ylabel("Accuracy")
plt.show()