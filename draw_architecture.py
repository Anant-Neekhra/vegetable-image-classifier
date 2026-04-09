import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(10,6))

ax.text(0.5, 0.9, "Input Image", ha='center', bbox=dict(boxstyle="round"))
ax.text(0.5, 0.75, "Preprocessing", ha='center', bbox=dict(boxstyle="round"))

ax.text(0.25, 0.55, "ML Pipeline\n(Random Forest)", ha='center', bbox=dict(boxstyle="round"))
ax.text(0.75, 0.55, "DL Pipeline\n(CNN)", ha='center', bbox=dict(boxstyle="round"))

ax.text(0.5, 0.35, "Prediction", ha='center', bbox=dict(boxstyle="round"))
ax.text(0.5, 0.2, "Streamlit UI", ha='center', bbox=dict(boxstyle="round"))

ax.axis('off')
plt.title("System Architecture")
plt.show()