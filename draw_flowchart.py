import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(6,8))

steps = [
    "Start",
    "Upload Image",
    "Preprocess Image",
    "Model Prediction",
    "Display Result",
    "End"
]

y = 0.9
for step in steps:
    ax.text(0.5, y, step, ha='center', bbox=dict(boxstyle="round"))
    y -= 0.12

ax.axis('off')
plt.title("Flowchart")
plt.show()