import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import KFold
import copy

# Set random seed for reproducibility
np.random.seed(42)
torch.manual_seed(42)

# Parameters
n_samples = 1000  # Number of patient samples
n_genomes = 500  # Number of representative genomes (features)
n_classes = 2    # Binary classification (disease/healthy)
n_informative = 50  # Number of genomes that actually influence the disease state

# "Informative genomes" (n_informative = 50) include all genomes that affect disease:
    # - Disease-causing genomes (harmful)
    # - Protective genomes (helpful)
    # - Interaction genomes (create combined effects)
    #
    # The remaining 450 genomes are "noise" - their presence/absence has no effect
    # on disease status and serves as background variation.

# Generate synthetic binary genomic data (presence/absence)
def generate_binary_genome_data():
    """
    Generate synthetic metagenomic data where:
    - Each row is a patient sample
    - Each column is a microbial genome
    - Values are binary (0=absent, 1=present)
    - A subset of genomes influences disease state
    """
    # Create random binary presence/absence matrix (sparse - most microbes absent)
    # Probability of 0.2 means each genome has a 20% chance of being present in any sample
    X = np.random.binomial(1, 0.35, size=(n_samples, n_genomes)).astype(float)
    
    # Create binary labels (0: healthy, 1: disease)
    y = np.zeros(n_samples)
    
    # Select which genomes will be influential for disease state
    informative_genomes = np.random.choice(n_genomes, n_informative, replace=False)
    
    # Split informative genomes into different effect groups
    disease_causing = informative_genomes[:n_informative//3]     # These increase disease risk
    protective = informative_genomes[n_informative//3:2*n_informative//3]  # These reduce disease risk
    interaction_group1 = informative_genomes[2*n_informative//3:4*n_informative//5]  # Interaction group 1
    interaction_group2 = informative_genomes[4*n_informative//5:]  # Interaction group 2
    
    # Assign disease status based on genomic patterns
    for i in range(n_samples):
        # Count how many disease-causing genomes are present
        disease_score = 2.5 * np.sum(X[i, disease_causing])
        
        # Count how many protective genomes are present
        protective_score = 2.0 * np.sum(X[i, protective])
        
        # Check for interaction pattern (both groups present together increases risk)
        interaction1_present = np.sum(X[i, interaction_group1]) > 0
        interaction2_present = np.sum(X[i, interaction_group2]) > 0
        interaction_effect = 1 if (interaction1_present and interaction2_present) else 0
        
        # Calculate final disease risk score
        risk_score = disease_score - protective_score + 3 * interaction_effect
        
        # Assign disease status probabilistically based on risk score
        # Higher risk score = higher probability of disease
        disease_probability = 1 / (1 + np.exp(-risk_score + 2))  # Sigmoid function with offset
        y[i] = np.random.binomial(1, disease_probability)
        
    # Create genome names
    genome_names = [f"Genome_{i}" for i in range(n_genomes)]
    
    # Create DataFrame for easier manipulation
    genome_df = pd.DataFrame(X, columns=genome_names)
    genome_df['disease_state'] = y
    
    # Record which genomes are actually informative (for later validation)
    informative_genome_names = [genome_names[i] for i in informative_genomes]
    
    # Record additional information about genome effects
    genome_effects = {}
    for i in disease_causing:
        genome_effects[genome_names[i]] = "disease_causing"
    for i in protective:
        genome_effects[genome_names[i]] = "protective"
    for i in interaction_group1:
        genome_effects[genome_names[i]] = "interaction_group1"
    for i in interaction_group2:
        genome_effects[genome_names[i]] = "interaction_group2"
    
    return genome_df, informative_genome_names, informative_genomes, genome_effects

# Disease Risk Model Explanation:
    # The disease risk for each sample is calculated based on microbial presence:
    # 1. Disease-causing genomes: Each present genome adds to disease risk
    # 2. Protective genomes: Each present genome reduces disease risk
    # 3. Interacting genomes: Specific combinations of genomes create additional risk
    # 4. Noise genomes: Most genomes (450/500) have no effect on disease state
    #
    # The risk score formula is:
    #   risk_score = (sum of disease-causing genomes present) 
    #              - (sum of protective genomes present) 
    #              + 3*(interaction effect if both groups present)
    #
    # This score is converted to a probability using a sigmoid function:
    #   disease_probability = 1 / (1 + exp(-risk_score + 2))
    #
    # Then disease status is randomly assigned according to this probability.
    # This creates realistic, probabilistic relationships between microbes and disease.

# Generate data
genome_data, informative_genome_names, informative_genome_indices, genome_effects = generate_binary_genome_data()

# Split into features and target
X = genome_data.drop('disease_state', axis=1)
y = genome_data['disease_state']

# Print basic information about the dataset
print(f"Data shape: {X.shape}")
print(f"Number of disease samples: {int(np.sum(y))}")
print(f"Number of healthy samples: {len(y) - int(np.sum(y))}")
print(f"Number of total genomes: {len(X.columns)}")
print(f"First 5 genomes in dataset: {list(X.columns)[:5]}")

# Basic data visualization - frequency of each genome
plt.figure(figsize=(10, 5))
genome_freq = X.mean(axis=0).sort_values(ascending=False)
plt.bar(range(50), genome_freq.values[:50])
plt.title('Frequency of Top 50 Most Common Genomes')
plt.xlabel('Genome Index')
plt.ylabel('Frequency (Proportion of Samples)')
plt.savefig('genome_frequencies.png')
plt.close()

# Analyze relationship between each genome and disease
correlations = {}
for col in X.columns:
    phi_coef = np.corrcoef(X[col], y)[0, 1]  # Phi coefficient (correlation for binary variables)
    correlations[col] = phi_coef

# Sort by absolute correlation
sorted_correlations = sorted(correlations.items(), key=lambda x: abs(x[1]), reverse=True)

# Print top correlations
# Print top correlations (with direction indicator)
print("\nTop genome correlations with disease:")
for genome, corr in sorted_correlations[:10]:
    direction = "negative" if corr < 0 else "positive"
    print(f"{genome}: {corr:.3f} ({direction})")

# Plot top correlations
plt.figure(figsize=(12, 6))
top_genomes = [x[0] for x in sorted_correlations[:15]]
top_corrs = [x[1] for x in sorted_correlations[:15]]
colors = ['red' if c < 0 else 'green' for c in top_corrs]
plt.bar(top_genomes, top_corrs, color=colors)
plt.xticks(rotation=90)
plt.title('Top 15 Genomes by Correlation with Disease')
plt.ylabel('Correlation (Phi Coefficient)')
plt.axhline(y=0, color='black', linestyle='-', alpha=0.3)
plt.tight_layout()
plt.savefig('genome_correlations.png')
plt.close()

# PyTorch-specific code begins here
# Convert data to PyTorch tensors
X_tensor = torch.FloatTensor(X.values)
y_tensor = torch.LongTensor(y.values)

# Define a train/test split ratio
test_size = 0.2
test_samples = int(n_samples * test_size)
train_samples = n_samples - test_samples

# Split the data (manual split without scikit-learn)
indices = torch.randperm(n_samples)
train_indices = indices[:train_samples]
test_indices = indices[train_samples:]

X_train = X_tensor[train_indices]
y_train = y_tensor[train_indices]
X_test = X_tensor[test_indices]
y_test = y_tensor[test_indices]

# Create PyTorch datasets and dataloaders
train_dataset = TensorDataset(X_train, y_train)
test_dataset = TensorDataset(X_test, y_test)

batch_size = 16
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size)

# Define a Neural Network model for binary genomic data
class GenomeClassifier(nn.Module):
    def __init__(self, dropout_rate=0.3):
        super(GenomeClassifier, self).__init__()
        self.fc1 = nn.Linear(n_genomes, 128)
        self.dropout1 = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(128, 64)
        self.dropout2 = nn.Dropout(dropout_rate)
        self.fc3 = nn.Linear(64, 2)  # Binary classification
        
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.dropout1(x)
        x = torch.relu(self.fc2(x))
        x = self.dropout2(x)
        x = self.fc3(x)
        return x

# Create the model, loss function, and optimizer
model = GenomeClassifier()
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)  # Added weight decay for regularization

# Function to evaluate accuracy on the test set
def test_accuracy():
    model.eval()  # Set model to evaluation mode
    correct = 0
    total = 0
    with torch.no_grad():  # Disable gradient calculation for inference
        for inputs, labels in test_loader:
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    accuracy = 100 * correct / total
    print(f'Test Accuracy: {accuracy:.2f}%')
    return accuracy

# Early stopping utility
class EarlyStopping:
    def __init__(self, patience=5, min_delta=0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_model_state = None
        
    def __call__(self, score, model):
        if self.best_score is None:
            self.best_score = score
            self.best_model_state = model.state_dict().copy()
        elif score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.best_model_state = model.state_dict().copy()
            self.counter = 0
        return self.early_stop

# Training function with monitoring
# Training function with monitoring
def train_with_monitoring(epochs=20):
    print(f"Starting training for up to {epochs} epochs...")
    train_losses = []
    train_accs = []
    test_accs = []
    
    # Initialize early stopping
    early_stopping = EarlyStopping(patience=5)
    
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
            if i % 10 == 9:    # Print every 10 batches
                print(f'Epoch {epoch + 1}, Batch {i + 1}: Loss = {running_loss / 10:.3f}')
                train_losses.append(running_loss / 10)
                running_loss = 0.0
        
        # Calculate training accuracy for the whole epoch
        train_acc = 100 * correct / total
        train_accs.append(train_acc)
        print(f'Training Accuracy: {train_acc:.2f}%')
        
        # Calculate test accuracy
        test_acc = test_accuracy()
        test_accs.append(test_acc)
        
        # Check for early stopping
        if early_stopping(test_acc, model):
            print(f"Early stopping triggered at epoch {epoch+1}")
            # Restore best model
            model.load_state_dict(early_stopping.best_model_state)
            break
        
        # Create a plot comparing training and test accuracy
        plt.figure(figsize=(10, 5))
        plt.plot(range(1, epoch + 2), train_accs, 'b-', label='Training Acc')
        plt.plot(range(1, epoch + 2), test_accs, 'r-', label='Test Acc')
        plt.title('Training vs Test Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy (%)')
        plt.legend()
        plt.grid(True)
        plt.savefig(f'genome_accuracy_comparison.png')
        plt.close()
    
    # Final plot after all epochs
    plt.figure(figsize=(12, 5))
    
    # Plot accuracies
    plt.subplot(1, 2, 1)
    epochs_run = len(train_accs)
    plt.plot(range(1, epochs_run + 1), train_accs, 'b-', label='Training Acc')
    plt.plot(range(1, epochs_run + 1), test_accs, 'r-', label='Test Acc')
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
    plt.savefig('genome_training_summary.png')
    plt.close()
    
    print("Training complete. See 'genome_training_summary.png' for performance graphs.")
    return train_accs, test_accs

# Feature importance analysis
def analyze_feature_importance():
    # Extract weights from the first layer
    weights = model.fc1.weight.data.abs().mean(dim=0).cpu().numpy()
    
    # Get indices of features sorted by importance
    sorted_indices = np.argsort(weights)[::-1]
    
    # Prepare genome names 
    genome_names = X.columns
    
    # Plot top 20 features
    plt.figure(figsize=(10, 6))
    plt.barh(range(20), weights[sorted_indices[:20]])
    plt.yticks(range(20), [genome_names[i] for i in sorted_indices[:20]])
    plt.xlabel('Importance Score')
    plt.ylabel('Genome')
    plt.title('Top 20 Most Important Genomes for Disease Prediction')
    plt.tight_layout()
    plt.savefig('genome_importance.png')
    plt.close()
    
    print("Feature importance analysis completed. See 'genome_importance.png'")
    
    # Return the top genomes - no comparison to "ground truth"
    return sorted_indices, weights

# Analyze genome combinations using logistic regression
def analyze_genome_combinations():
    """Use logistic regression coefficients to find important genome interactions"""
    from sklearn.linear_model import LogisticRegression
    
    # Train a logistic regression model
    log_reg = LogisticRegression(C=1.0, max_iter=1000)
    log_reg.fit(X_train.numpy(), y_train.numpy())
    
    # Get coefficients
    coeffs = log_reg.coef_[0]
    
    # Find genomes with strong positive and negative effects
    top_pos_idx = np.argsort(coeffs)[-10:]
    top_neg_idx = np.argsort(coeffs)[:10]
    
    genome_names = X.columns
    
    print("\nGenomes with strongest positive association with disease:")
    for idx in reversed(top_pos_idx):
        genome_name = genome_names[idx]
        print(f"{genome_name}: coefficient={coeffs[idx]:.3f}")
        
    print("\nGenomes with strongest negative association with disease:")
    for idx in top_neg_idx:
        genome_name = genome_names[idx]
        print(f"{genome_name}: coefficient={coeffs[idx]:.3f}")
    
    # Look for potential interactions by examining co-occurrence patterns
    print("\nAnalyzing potential genome interactions...")
    
    # Get the most important genomes according to both models
    important_idx = set(np.concatenate([top_pos_idx, top_neg_idx, sorted_indices[:20]]))
    important_genomes = [genome_names[i] for i in important_idx]
    
    # Calculate co-occurrence matrix for these genomes
    important_X = X[important_genomes]
    co_occurrence = important_X.T.dot(important_X.values)
    
    # Find pairs with high co-occurrence in disease samples
    disease_samples = X[y == 1]
    disease_co_occurrence = disease_samples[important_genomes].T.dot(disease_samples[important_genomes].values)
    
    # Normalize by overall co-occurrence to find enriched pairs in disease
    ratio = np.zeros_like(disease_co_occurrence.values)
    np.divide(disease_co_occurrence.values, co_occurrence.values, 
              out=ratio, where=co_occurrence.values!=0)
    
    # Create a heatmap of co-occurrence ratios
    plt.figure(figsize=(12, 10))
    plt.imshow(ratio, cmap='hot')
    plt.colorbar(label='Disease Enrichment Ratio')
    plt.title('Co-occurrence Enrichment in Disease Samples')
    plt.xticks(range(len(important_genomes)), important_genomes, rotation=90)
    plt.yticks(range(len(important_genomes)), important_genomes)
    plt.tight_layout()
    plt.savefig('genome_co_occurrence.png')
    plt.close()
    
    # Find top interaction pairs
    np.fill_diagonal(ratio, 0)  # Ignore self-interactions
    flat_idx = np.argsort(ratio.flatten())[-10:]
    pairs = [(flat_idx[i] // len(important_genomes), flat_idx[i] % len(important_genomes)) 
             for i in range(len(flat_idx))]
    
    print("\nTop genome pairs enriched in disease samples:")
    for i, j in pairs:
        genome1 = important_genomes[i]
        genome2 = important_genomes[j]
        print(f"{genome1} + {genome2}: {ratio[i, j]:.2f}x enrichment in disease")
    
    return important_genomes, ratio

# Confusion Matrix
def plot_confusion_matrix():
    model.eval()  # Set model to evaluation mode
    # Predict on test set
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for inputs, labels in test_loader:
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # Create and plot confusion matrix
    cm = np.zeros((2, 2), dtype=int)
    for pred, true in zip(all_preds, all_labels):
        cm[true][pred] += 1
        
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, cmap='Blues')
    plt.colorbar()
    plt.xlabel('Predicted Class')
    plt.ylabel('True Class')
    plt.title('Confusion Matrix')
    plt.xticks([0, 1], ['Healthy', 'Disease'])
    plt.yticks([0, 1], ['Healthy', 'Disease'])
    
    # Add count labels
    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(cm[i, j]), 
                    ha="center", va="center", 
                    color="white" if cm[i, j] > cm.max()/2 else "black")
    
    plt.savefig('genome_confusion_matrix.png')
    plt.close()
    
    print("Confusion matrix created. See 'genome_confusion_matrix.png'")
    
    return cm



if __name__ == "__main__":
    print("Training model...")
    train_accs, test_accs = train_with_monitoring(epochs=20)
    
    print("\nFinal test accuracy:")
    test_accuracy()
    
    print("\nAnalyzing feature importance...")
    sorted_indices, weights = analyze_feature_importance()
    
    # Generate confusion matrix
    print("\nGenerating confusion matrix...")
    cm = plot_confusion_matrix()
    
    try:
        # Analyze genome combinations
        print("\nAnalyzing genome combinations...")
        important_genomes, enrichment_ratio = analyze_genome_combinations()
    except ImportError:
        print("Skipping genome combination analysis (scikit-learn not available)")
    
    # Overfitting analysis
    max_test_acc = max(test_accs)
    max_test_epoch = test_accs.index(max_test_acc) + 1
    final_test_acc = test_accs[-1]
    
    print("\nOverfitting Analysis:")
    print(f"Maximum test accuracy: {max_test_acc:.2f}% (at epoch {max_test_epoch})")
    print(f"Final test accuracy: {final_test_acc:.2f}% (at epoch {len(test_accs)})")
    
    print("\nSummary of Key Findings:")
    print("1. This model can predict disease states from binary genomic presence/absence data")
    print("2. The model identified several informative genomes that influence disease")
    print("3. Some genome combinations show enriched co-occurrence in disease samples")
    print("4. Using early stopping helped prevent overfitting during training")