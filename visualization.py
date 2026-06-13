import matplotlib.pyplot as plt
import numpy as np
import os
from collections import Counter
from torchvision.datasets import EuroSAT

def plot_class_distribution(dataset, save_path=None):
    """
    Plots the distribution of classes in the EuroSAT dataset.
    Generates a publication-quality bar chart.
    """
    targets = [t for _, t in dataset] if not hasattr(dataset, 'targets') else dataset.targets
    class_names = dataset.classes
    
    counts = Counter(targets)
    # Sort by class index for consistency
    labels = [class_names[i] for i in range(len(class_names))]
    values = [counts[i] for i in range(len(class_names))]
    
    plt.figure(figsize=(12, 6))
    bars = plt.bar(labels, values, color='#4C72B0', edgecolor='black', alpha=0.8)
    
    plt.title('EuroSAT Dataset Class Distribution', fontsize=18, pad=20)
    plt.xlabel('Land Cover Class', fontsize=14)
    plt.ylabel('Number of Images', fontsize=14)
    plt.xticks(rotation=45, ha='right', fontsize=12)
    plt.yticks(fontsize=12)
    
    # Add value labels on top of bars
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 100, int(yval), ha='center', va='bottom', fontsize=10)
        
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved class distribution plot to {save_path}")
    else:
        plt.show()

def plot_sample_images(dataset, class_names, num_samples_per_class=1, save_path=None):
    """
    Plots a grid of sample images from each class in the dataset.
    """
    num_classes = len(class_names)
    fig, axes = plt.subplots(num_samples_per_class, num_classes, 
                             figsize=(2.5 * num_classes, 2.5 * num_samples_per_class))
    
    if num_samples_per_class == 1:
        axes = np.expand_dims(axes, 0)
        
    samples_plotted = {i: 0 for i in range(num_classes)}
    
    for img, label in dataset:
        if samples_plotted[label] < num_samples_per_class:
            ax = axes[samples_plotted[label], label]
            # Convert PIL image to numpy array for plotting if it's not a tensor
            if not isinstance(img, np.ndarray):
                img = np.array(img)
            ax.imshow(img)
            if samples_plotted[label] == 0:
                ax.set_title(class_names[label], fontsize=12, pad=10)
            ax.axis('off')
            samples_plotted[label] += 1
            
        if all(v == num_samples_per_class for v in samples_plotted.values()):
            break
            
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved sample images to {save_path}")
    else:
        plt.show()

def denormalize(tensor, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]):
    """
    Denormalizes a tensor image for visualization purposes.
    """
    tensor = tensor.clone()
    for t, m, s in zip(tensor, mean, std):
        t.mul_(s).add_(m)
    return torch.clamp(tensor, 0, 1)
