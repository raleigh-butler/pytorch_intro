import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np

# Set random seed for reproducibility
torch.manual_seed(42)

# Define a simple neural network
class SimpleNN(nn.Module):
    def __init__(self):
        super(SimpleNN, self).__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(28*28, 128)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(128, 10)
        
    def forward(self, x):
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

# Data transformations
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

# Load MNIST dataset
train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
test_dataset = datasets.MNIST('./data', train=False, download=True, transform=transform)

# Create a small subset for training (for faster execution)
train_subset, _ = torch.utils.data.random_split(train_dataset, [5000, 55000])
train_loader = DataLoader(train_subset, batch_size=64, shuffle=True)

# Create test loader for the full test set
test_loader = DataLoader(test_dataset, batch_size=1000)

# Create the model, loss function, and optimizer
model = SimpleNN()
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)  # Using Adam optimizer

# Function to evaluate accuracy on the test set
def test_accuracy():
    model.eval()  # Set model to evaluation mode
    correct = 0
    total = 0
    with torch.no_grad():  # Disable gradient calculation for inference
        for images, labels in test_loader:
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    accuracy = 100 * correct / total
    print(f'Test Accuracy: {accuracy:.2f}%')
    return accuracy

# REPLACE old train function with this monitoring version
def train_with_monitoring(epochs=10):
    print(f"Starting training for {epochs} epochs...")
    train_losses = []
    train_accs = []
    test_accs = []
    
    for epoch in range(epochs):
        # Training phase
        model.train()  # Set model to training mode
        running_loss = 0.0
        correct = 0
        total = 0
        
        for i, (inputs, labels) in enumerate(train_loader):
            # Zero the parameter gradients
            optimizer.zero_grad()
            
            # Forward + backward + optimize
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            # Track training accuracy
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            # Print statistics
            running_loss += loss.item()
            if i % 20 == 19:    # Print every 20 batches
                print(f'Epoch {epoch + 1}, Batch {i + 1}: Loss = {running_loss / 20:.3f}')
                train_losses.append(running_loss / 20)
                running_loss = 0.0
        
        # Calculate training accuracy for the whole epoch
        train_acc = 100 * correct / total
        train_accs.append(train_acc)
        print(f'Training Accuracy: {train_acc:.2f}%')
        
        # Calculate test accuracy
        test_acc = test_accuracy()
        test_accs.append(test_acc)
        
        # Create a plot comparing training and test accuracy
        plt.figure(figsize=(10, 5))
        plt.plot(range(1, epoch + 2), train_accs, 'b-', label='Training Acc')
        plt.plot(range(1, epoch + 2), test_accs, 'r-', label='Test Acc')
        plt.title('Training vs Test Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy (%)')
        plt.legend()
        plt.grid(True)
        plt.savefig(f'accuracy_comparison.png')
        plt.close()
    
    # Final plot after all epochs
    plt.figure(figsize=(12, 5))
    
    # Plot accuracies
    plt.subplot(1, 2, 1)
    plt.plot(range(1, epochs + 1), train_accs, 'b-', label='Training Acc')
    plt.plot(range(1, epochs + 1), test_accs, 'r-', label='Test Acc')
    plt.title('Training vs Test Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.grid(True)
    
    # Plot losses
    plt.subplot(1, 2, 2)
    plt.plot(train_losses)
    plt.title('Training Loss')
    plt.xlabel('Batch (x20)')
    plt.ylabel('Loss')
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('training_summary.png')
    plt.close()
    
    print("Training complete. See 'training_summary.png' for performance graphs.")
    return train_accs, test_accs

# Run a quick test on a single image
def test_single_image():
    model.eval()  # Set model to evaluation mode
    # Get a sample image
    dataiter = iter(train_loader)
    images, labels = next(dataiter)
    single_image = images[0].unsqueeze(0)  # Add batch dimension
    
    # Make prediction
    with torch.no_grad():
        outputs = model(single_image)
        _, predicted = torch.max(outputs, 1)
        
    print(f'True Label: {labels[0]}, Predicted: {predicted.item()}')
    
    return single_image, labels[0], predicted.item()

# Feature importance analysis
def analyze_feature_importance():
    # Extract weights from the first layer
    weights = model.fc1.weight.data.abs().mean(dim=0).cpu().numpy()
    
    # Get indices of features sorted by importance
    sorted_indices = np.argsort(weights)[::-1]
    
    # Prepare pixel names (for MNIST, these are just positions)
    pixel_names = [f"Pixel_{i//28},{i%28}" for i in range(28*28)]
    
    # Plot top 20 features
    plt.figure(figsize=(10, 6))
    plt.barh(range(20), weights[sorted_indices[:20]])
    plt.yticks(range(20), [pixel_names[i] for i in sorted_indices[:20]])
    plt.xlabel('Importance Score')
    plt.ylabel('Pixel Position')
    plt.title('Top 20 Most Important Pixels for Digit Recognition')
    plt.tight_layout()
    plt.savefig('feature_importance.png')
    plt.close()
    
    print("Feature importance analysis completed. See 'feature_importance.png'")
    
    # Visualize the important pixels on a blank image
    importance_image = np.zeros((28, 28))
    for i in range(28*28):
        row, col = i // 28, i % 28
        importance_image[row, col] = weights[i]
    
    plt.figure(figsize=(6, 6))
    plt.imshow(importance_image, cmap='hot')
    plt.colorbar(label='Importance')
    plt.title('Pixel Importance Heatmap')
    plt.savefig('importance_heatmap.png')
    plt.close()
    
    print("Importance heatmap created. See 'importance_heatmap.png'")
    
    return sorted_indices, weights

# Confusion Matrix
def plot_confusion_matrix():
    model.eval()  # Set model to evaluation mode
    # Predict on test set
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # Create and plot confusion matrix
    cm = np.zeros((10, 10), dtype=int)
    for pred, true in zip(all_preds, all_labels):
        cm[true][pred] += 1
        
    plt.figure(figsize=(10, 8))
    plt.imshow(cm, cmap='Blues')
    plt.colorbar()
    plt.xlabel('Predicted Digit')
    plt.ylabel('True Digit')
    plt.title('Confusion Matrix')
    plt.xticks(range(10))
    plt.yticks(range(10))
    
    # Add count labels
    for i in range(10):
        for j in range(10):
            plt.text(j, i, str(cm[i, j]), 
                    ha="center", va="center", 
                    color="white" if cm[i, j] > cm.max()/2 else "black")
    
    plt.savefig('confusion_matrix.png')
    plt.close()
    
    print("Confusion matrix created. See 'confusion_matrix.png'")
    
    return cm

# Visualize Misclassifications
def visualize_mistakes():
    model.eval()  # Set model to evaluation mode
    mistakes = []
    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            
            # Find mistakes
            mask = (predicted != labels)
            mistake_images = images[mask]
            mistake_labels = labels[mask]
            mistake_preds = predicted[mask]
            
            # Add up to 9 mistakes
            for img, true, pred in zip(mistake_images, mistake_labels, mistake_preds):
                mistakes.append((img, true.item(), pred.item()))
                if len(mistakes) >= 9:
                    break
            
            if len(mistakes) >= 9:
                break
    
    # Plot mistakes
    if mistakes:
        fig, axes = plt.subplots(3, 3, figsize=(8, 8))
        for i, (img, true, pred) in enumerate(mistakes[:9]):  # Ensure we only use 9
            ax = axes[i//3, i%3]
            ax.imshow(img.squeeze().cpu().numpy(), cmap='gray')
            ax.set_title(f'True: {true}, Pred: {pred}')
            ax.axis('off')
        plt.tight_layout()
        plt.savefig('misclassifications.png')
        plt.close()
        
        print("Misclassification examples saved. See 'misclassifications.png'")
    else:
        print("No misclassifications found in the batches processed.")

if __name__ == "__main__":
    print("Training model...")
    train_accs, test_accs = train_with_monitoring(epochs=15)  # Increased to 15 epochs
    
    print("\nTesting on a single image...")
    test_single_image()
    
    print("\nFinal test accuracy:")
    test_accuracy()
    
    print("\nAnalyzing feature importance...")
    analyze_feature_importance()
    
    print("\nGenerating confusion matrix...")
    plot_confusion_matrix()
    
    print("\nVisualizing misclassified examples...")
    visualize_mistakes()
    
    # Check for overfitting
    max_test_acc = max(test_accs)
    max_test_epoch = test_accs.index(max_test_acc) + 1
    final_test_acc = test_accs[-1]
    
    print("\nOverfitting Analysis:")
    print(f"Maximum test accuracy: {max_test_acc:.2f}% (at epoch {max_test_epoch})")
    print(f"Final test accuracy: {final_test_acc:.2f}% (at epoch {len(test_accs)})")
    
    if max_test_acc > final_test_acc:
        drop = max_test_acc - final_test_acc
        print(f"Potential overfitting detected: Accuracy dropped by {drop:.2f}% after epoch {max_test_epoch}")
    else:
        print("No clear sign of overfitting: Test accuracy did not decline.")