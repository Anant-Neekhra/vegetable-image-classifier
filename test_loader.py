from data_loader import train_data

print("Class indices:")
print(train_data.class_indices)

print("\nTotal training samples:", train_data.samples)
print("Batch size:", train_data.batch_size)