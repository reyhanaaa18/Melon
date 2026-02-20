import pandas as pd

# After the training loop, create a DataFrame to display the results
results = pd.DataFrame({
    'Epoch': range(1, num_epochs + 1),
    'Training Loss': train_loss,
    'Validation Loss': val_loss,
    'Training Accuracy (%)': train_accuracy,
    'Validation Accuracy (%)': val_accuracy
})

# Display the summary table
print("\nSummary Table:")
print(results)

# Save the summary to a CSV file if needed
results.to_csv('training_summary_CNN.csv', index=False)

# Save the model
torch.save(model.state_dict(), 'BatchSimplenet_v1.pth')

# Plot Loss
plt.figure(figsize=(10, 10))
plt.plot(train_loss, label='Training Loss')
plt.plot(val_loss, label='Validation Loss')
plt.legend()
plt.show()

# Plot Accuracy
plt.figure(figsize=(10, 10))
plt.plot(train_accuracy, label='Training Accuracy')
plt.plot(val_accuracy, label='Validation Accuracy')
plt.legend()
plt.show()
