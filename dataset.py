import os
import torch
from torchvision.datasets import EuroSAT
from torch.utils.data import Dataset, DataLoader, random_split
from src.preprocessing import get_transforms

class DatasetWrapper(Dataset):
    """
    A wrapper class to apply specific transforms to dataset subsets.
    This is necessary because random_split doesn't allow different 
    transforms for train/val/test splits directly.
    """
    def __init__(self, subset, transform=None):
        self.subset = subset
        self.transform = transform
        
    def __getitem__(self, index):
        x, y = self.subset[index]
        if self.transform:
            x = self.transform(x)
        return x, y
        
    def __len__(self):
        return len(self.subset)

def get_dataloaders(data_dir='./data', batch_size=32, image_size=224, num_workers=2, download=True):
    """
    Downloads and prepares the EuroSAT dataset, splits it into train, val, test,
    and returns DataLoaders along with class names.
    """
    transforms_dict = get_transforms(image_size=image_size)
    
    # Load the base dataset without transforms first
    full_dataset = EuroSAT(root=data_dir, download=download)
    
    # Calculate split sizes: 70% train, 15% validation, 15% test
    total_size = len(full_dataset)
    train_size = int(0.7 * total_size)
    val_size = int(0.15 * total_size)
    test_size = total_size - train_size - val_size
    
    # Split the dataset
    generator = torch.Generator().manual_seed(42) # For reproducibility
    train_dataset, val_dataset, test_dataset = random_split(
        full_dataset, [train_size, val_size, test_size], generator=generator
    )
    
    # Wrap subsets with their respective transforms
    train_wrapper = DatasetWrapper(train_dataset, transform=transforms_dict['train'])
    val_wrapper = DatasetWrapper(val_dataset, transform=transforms_dict['val'])
    test_wrapper = DatasetWrapper(test_dataset, transform=transforms_dict['test'])
    
    # Create DataLoaders
    train_loader = DataLoader(train_wrapper, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_wrapper, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_wrapper, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    
    class_names = full_dataset.classes
    
    return train_loader, val_loader, test_loader, class_names
