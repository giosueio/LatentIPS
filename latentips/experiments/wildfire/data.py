import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
from pathlib import Path

class WildfireDataset(Dataset):
    def __init__(self, data_dir, max_days=14, size=64):
        """
        Wildfire dataset loader for LatentIPS integration
        
        Args:
            data_dir: Directory containing NPZ trajectory files
            max_days: Maximum sequence length (capped at 14)
            size: Spatial crop size (capped at 64)
        """
        self.data_dir = data_dir
        self.max_days = min(max_days, 14)
        self.size = min(size, 64)
        
        # Find all trajectory files
        self.trajectory_files = []
        for file_path in Path(data_dir).glob("trajectory_*.npz"):
            self.trajectory_files.append(str(file_path))
        
        if len(self.trajectory_files) == 0:
            raise ValueError(f"No trajectory files found in {data_dir}")
            
        print(f"Found {len(self.trajectory_files)} trajectory files")
    
    def __len__(self):
        return len(self.trajectory_files)
    
    def __getitem__(self, idx):
        # Load trajectory data
        data = np.load(self.trajectory_files[idx], allow_pickle=True)
        viirs = data['viirs']  # (14, 3, 64, 64)
        wildfire = data['wildfire']  # (14, 64, 64)
        
        # Truncate temporal dimension
        viirs = viirs[:self.max_days]  # (max_days, 3, 64, 64)
        wildfire = wildfire[:self.max_days]  # (max_days, 64, 64)
        
        # Center crop spatial dimensions if needed
        if self.size < 64:
            center = 32  # 64 // 2
            half_size = self.size // 2
            start = center - half_size
            end = center + half_size
            
            viirs = viirs[:, :, start:end, start:end]  # (max_days, 3, size, size)
            wildfire = wildfire[:, start:end, start:end]  # (max_days, size, size)
        
        # Convert to torch tensors first
        viirs = torch.from_numpy(viirs).float()  # (T, C, H, W)
        # substitute nan with -1
        viirs = torch.nan_to_num(viirs, nan=-1.0)
        wildfire = torch.from_numpy(wildfire).float()  # (T, H, W)
        
        # Create discrete time steps
        T = wildfire.shape[0]
        obs_times = torch.arange(T, dtype=torch.float32)  # [0, 1, 2, ..., T-1]
        
        # Create context dictionary for LatentIPS
        context = {
            'obs_states': wildfire,        # (T, H, W)
            'obs_times': obs_times,          # (T,)
            'node_features': viirs,  # (T, C, H, W)
        }
        
        return context

def create_wildfire_dataloader(data_dir, batch_size=4, max_days=14, size=64, shuffle=True, num_workers=0):
    """
    Create a DataLoader for wildfire trajectories
    
    Args:
        data_dir: Directory containing NPZ trajectory files
        batch_size: Batch size
        max_days: Maximum sequence length (capped at 14)
        size: Spatial crop size (capped at 64)
        shuffle: Whether to shuffle data
        num_workers: Number of worker processes
    
    Returns:
        DataLoader instance
    """
    dataset = WildfireDataset(data_dir, max_days=max_days, size=size)
    
    def collate_fn(batch):
        """Custom collate function to handle the context dictionaries"""
        # Stack all contexts
        batch_context = {}
        for key in batch[0].keys():
            if key == 'adj_matrix':
                # Keep individual adjacency matrices (they're all the same)
                batch_context[key] = batch[0][key]
            elif key == 'mask':
                # Handle None masks
                batch_context[key] = None
            else:
                # Stack along batch dimension
                batch_context[key] = torch.stack([item[key] for item in batch], dim=0)
        
        return batch_context
    
    return DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=shuffle, 
        num_workers=num_workers,
        collate_fn=collate_fn
    )
