# Import necessary libraries for data science, visualization, and deep learning
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# Set random seed for reproducibility
np.random.seed(42)
torch.manual_seed(42)

# Define parameters for synthetic data generation
n_samples = 200  # Number of patient samples
n_genes = 500    # Number of genes (features)
n_classes = 2    # Binary classification (disease/healthy)
n_informative = 50  # Number of genes that actually influence the disease state

# Function to generate synthetic gene expression data
def generate_gene_data():
    # Create random gene expression values following log-normal distribution (typical in genomics)
    X = np.random.lognormal(mean=0, sigma=1.5, size=(n_samples, n_genes))
    
    # Log transform data (common in gene expression analysis)
    X = np.log2(X + 1)
    
    # Initialize all samples as healthy (0)
    y = np.zeros(n_samples)
    
    # Randomly select which genes will influence disease state
    informative_genes = np.random.choice(n_genes, n_informative, replace=False)
    
    # Modify expression values for disease samples (second half of dataset)
    for i in range(n_samples // 2, n_samples):
        # Up-regulate some genes (increase expression)
        up_regulated = informative_genes[:n_informative//2]
        X[i, up_regulated] *= np.random.uniform(1.5, 2.5, size=len(up_regulated))
        
        # Down-regulate other genes (decrease expression)
        down_regulated = informative_genes[n_informative//2:]
        X[i, down_regulated] *= np.random.uniform(0.2, 0.5, size=len(down_regulated))
        
        # Mark as disease (1)
        y[i] = 1
        
    # Create gene names for the dataset
    gene_names = [f"Gene_{i}" for i in range(n_genes)]
    
    # Create DataFrame with gene expression and disease state
    gene_df = pd.DataFrame(X, columns=gene_names)
    gene_df['disease_state'] = y
    
    # Record which genes are actually informative (for validation)
    informative_gene_names = [gene_names[i] for i in informative_genes]
    
    return gene_df, informative_gene_names, informative_genes

# Generate the synthetic dataset
gene_data, informative_gene_names, informative_gene_indices = generate_gene_data()

# Split into features (X) and target (y)
X = gene_data.drop('disease_state', axis=1)
y = gene_data['disease_state']

# Print basic dataset information
print(f"Data shape: {X.shape}")
print(f"Number of disease samples: {np.sum(y)}")
print(f"Number of healthy samples: {len(y) - np.sum(y)}")
print(f"First 5 informative genes: {informative_gene_names[:5]}")

# Convert data to PyTorch tensors for model training
X_tensor = torch.FloatTensor(X.values)
y_tensor = torch.LongTensor(y.values)

# Create train/test split (80/20)
test_size = 0.2
test_samples = int(n_samples * test_size)
train_samples = n_samples - test_samples

# Split indices randomly
indices = torch.randperm(n_samples)
train_indices = indices[:train_samples]
test_indices = indices[train_samples:]

# Create train and test sets
X_train = X_tensor[train_indices]
y_train = y_tensor[train_indices]
X_test = X_tensor[test_indices]
y_test = y_tensor[test_indices]

# Create PyTorch datasets and dataloaders for efficient batch processing
train_dataset = TensorDataset(X_train, y_train)
test_dataset = TensorDataset(X_test, y_test)

batch_size = 16
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size)

# Define a simple Neural Network for gene expression classification
class GeneExpressionNN(nn.Module):
    def __init__(self):
        super(GeneExpressionNN, self).__init__()
        self.fc1 = nn.Linear(n_genes, 128)  # First fully connected layer
        self.relu = nn.ReLU()  # Activation function
        self.fc2 = nn.Linear(128, 2)  # Output layer (2 classes)
        
    def forward(self, x):
        x = self.fc1(x)  # First layer
        x = self.relu(x)  # Apply activation
        x = self.fc2(x)  # Output layer
        return x

# Initialize model, loss function, and optimizer
model = GeneExpressionNN()
criterion = nn.CrossEntropyLoss()  # Loss function for classification
optimizer = optim.Adam(model.parameters(), lr=0.001)  # Adam optimizer

# Function to evaluate model accuracy on test set
def test_accuracy():
    model.eval()  # Set model to evaluation mode
    correct = 0
    total = 0
    with torch.no_grad():  # Disable gradient calculation (more efficient)
        for inputs, labels in test_loader:
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)  # Get predicted class
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    accuracy = 100 * correct / total
    print(f'Test Accuracy: {accuracy:.2f}%')
    return accuracy

# Training function with progress monitoring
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
            # Zero the parameter gradients (clear previous gradients)
            optimizer.zero_grad()
            
            # Forward pass, compute loss, backward pass, optimize
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            # Track training accuracy
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            # Record loss statistics
            running_loss += loss.item()
            if i % 10 == 9:    # Print every 10 batches
                print(f'Epoch {epoch + 1}, Batch {i + 1}: Loss = {running_loss / 10:.3f}')
                train_losses.append(running_loss / 10)
                running_loss = 0.0
        
        # Calculate epoch-level training accuracy
        train_acc = 100 * correct / total
        train_accs.append(train_acc)
        print(f'Training Accuracy: {train_acc:.2f}%')
        
        # Calculate test accuracy
        test_acc = test_accuracy()
        test_accs.append(test_acc)
        
        # Create plot comparing training and test accuracy
        plt.figure(figsize=(10, 5))
        plt.plot(range(1, epoch + 2), train_accs, 'b-', label='Training Acc')
        plt.plot(range(1, epoch + 2), test_accs, 'r-', label='Test Acc')
        plt.title('Training vs Test Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy (%)')
        plt.legend()
        plt.grid(True)
        plt.savefig(f'gene_accuracy_comparison.png')
        plt.close()
    
    # Create final performance summary plots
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
    plt.xlabel('Batch (x10)')
    plt.ylabel('Loss')
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('gene_training_summary.png')
    plt.close()
    
    print("Training complete. See 'gene_training_summary.png' for performance graphs.")
    return train_accs, test_accs

# Analyze which genes the model considers most important
def analyze_feature_importance():
    # Extract weights from the first layer (larger weights = more important)
    weights = model.fc1.weight.data.abs().mean(dim=0).cpu().numpy()
    
    # Sort genes by importance
    sorted_indices = np.argsort(weights)[::-1]
    
    # Get gene names
    gene_names = X.columns
    
    # Plot top 20 most important genes
    plt.figure(figsize=(10, 6))
    plt.barh(range(20), weights[sorted_indices[:20]])
    plt.yticks(range(20), [gene_names[i] for i in sorted_indices[:20]])
    plt.xlabel('Importance Score')
    plt.ylabel('Gene')
    plt.title('Top 20 Most Important Genes for Disease Prediction')
    plt.tight_layout()
    plt.savefig('gene_importance.png')
    plt.close()
    
    print("Feature importance analysis completed. See 'gene_importance.png'")
    
    # Create a heatmap of all gene importance values
    importance_image = np.zeros((20, 25))  # Reshape for visualization (20x25=500)
    for i in range(n_genes):
        row, col = i // 25, i % 25
        if row < 20:  # Safety check
            importance_image[row, col] = weights[i]
    
    plt.figure(figsize=(10, 8))
    plt.imshow(importance_image, cmap='hot')
    plt.colorbar(label='Importance')
    plt.title('Gene Importance Heatmap')
    plt.xlabel('Gene Index (grouped)')
    plt.ylabel('Gene Group')
    plt.savefig('gene_importance_heatmap.png')
    plt.close()
    
    print("Importance heatmap created. See 'gene_importance_heatmap.png'")
    
    return sorted_indices, weights

# Generate and plot confusion matrix to visualize classification results
def plot_confusion_matrix():
    model.eval()  # Set model to evaluation mode
    # Collect all predictions and true labels
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for inputs, labels in test_loader:
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # Create confusion matrix (2x2 for binary classification)
    cm = np.zeros((2, 2), dtype=int)
    for pred, true in zip(all_preds, all_labels):
        cm[true][pred] += 1
        
    # Plot the confusion matrix
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, cmap='Blues')
    plt.colorbar()
    plt.xlabel('Predicted Class')
    plt.ylabel('True Class')
    plt.title('Confusion Matrix')
    plt.xticks([0, 1], ['Healthy', 'Disease'])
    plt.yticks([0, 1], ['Healthy', 'Disease'])
    
    # Add count labels to the matrix
    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(cm[i, j]), 
                    ha="center", va="center", 
                    color="white" if cm[i, j] > cm.max()/2 else "black")
    
    plt.savefig('gene_confusion_matrix.png')
    plt.close()
    
    print("Confusion matrix created. See 'gene_confusion_matrix.png'")
    
    return cm

# Visualize misclassified samples to understand error patterns
def visualize_mistakes():
    model.eval()  # Set model to evaluation mode
    mistakes = []
    with torch.no_grad():
        for inputs, labels in test_loader:
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            
            # Find samples where prediction was wrong
            mask = (predicted != labels)
            mistake_inputs = inputs[mask]
            mistake_labels = labels[mask]
            mistake_preds = predicted[mask]
            
            # Collect up to 9 mistakes for visualization
            for inp, true, pred in zip(mistake_inputs, mistake_labels, mistake_preds):
                mistakes.append((inp, true.item(), pred.item()))
                if len(mistakes) >= 9:
                    break
            
            if len(mistakes) >= 9:
                break
    
    # Plot the misclassified samples
    if mistakes:
        fig, axes = plt.subplots(3, 3, figsize=(15, 12))
        for i, (inp, true, pred) in enumerate(mistakes[:9]):
            ax = axes[i//3, i%3]
            
            # Show top genes for this misclassified sample
            sample_data = inp.cpu().numpy()
            
            # Select top 10 genes by expression level
            top_indices = np.argsort(np.abs(sample_data))[::-1][:10]
            x_values = [X.columns[j] for j in top_indices]
            y_values = sample_data[top_indices]
            
            # Plot bar chart of top gene expression
            bars = ax.bar(range(len(x_values)), y_values)
            
            # Color bars based on expression (up/down regulated)
            for j, bar in enumerate(bars):
                if y_values[j] > 0:
                    bar.set_color('blue')
                else:
                    bar.set_color('red')
            
            ax.set_title(f'True: {"Disease" if true == 1 else "Healthy"}, Pred: {"Disease" if pred == 1 else "Healthy"}')
            ax.set_xticks(range(len(x_values)))
            ax.set_xticklabels([f"G{j}" for j in top_indices], rotation=90)
            ax.set_ylim(-3, 3)  # Standardize y-axis for comparison
        
        plt.tight_layout()
        plt.savefig('gene_misclassifications.png')
        plt.close()
        
        print("Misclassification examples saved. See 'gene_misclassifications.png'")
    else:
        print("No misclassifications found in the batches processed.")

# Main execution block
if __name__ == "__main__":
    print("Training model...")
    train_accs, test_accs = train_with_monitoring(epochs=15)  # Train for 15 epochs
    
    print("\nFinal test accuracy:")
    test_accuracy()
    
    print("\nAnalyzing feature importance...")
    sorted_indices, weights = analyze_feature_importance()
    
    # Check if model identified the truly informative genes
    top_20_indices = sorted_indices[:20]
    informative_found = set(top_20_indices).intersection(set(informative_gene_indices))
    
    print(f"\nOf the {n_informative} informative genes, {len(informative_found)} were ranked in the top 20")
    
    # Generate and plot confusion matrix
    print("\nGenerating confusion matrix...")
    cm = plot_confusion_matrix()
    
    # Analyze misclassified examples
    print("\nVisualizing misclassified examples...")
    visualize_mistakes()
    
    # Check for overfitting by comparing max vs final accuracy
    max_test_acc = max(test_accs)
    max_test_epoch = test_accs.index(max_test_acc) + 1
    final_test_acc = test_accs[-1]
    
    print("\nOverfitting Analysis:")
    print(f"Maximum test accuracy: {max_test_acc:.2f}% (at epoch {max_test_epoch})")
    print(f"Final test accuracy: {final_test_acc:.2f}% (at epoch {len(test_accs)})")
    
    # Detect potential overfitting (if accuracy dropped significantly)
    if max_test_acc > final_test_acc + 1.0:  # 1% threshold
        drop = max_test_acc - final_test_acc
        print(f"Potential overfitting detected: Accuracy dropped by {drop:.2f}% after epoch {max_test_epoch}")
    else:
        print("No clear sign of overfitting: Test accuracy did not decline significantly.")