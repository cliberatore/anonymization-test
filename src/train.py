"""
Training script for QuantumDreamNet
Author: John Doe

Usage:
    python train.py --config experiments/config_baseline.yaml
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import argparse
import yaml
from pathlib import Path
from tqdm import tqdm

from model import QuantumDreamNet
from dataset import DreamDataset


def train_epoch(model, dataloader, optimizer, criterion, device):
    """Single training epoch"""
    model.train()
    total_loss = 0

    for batch_idx, (images, _) in enumerate(tqdm(dataloader, desc="Training")):
        images = images.to(device)

        # Forward pass - model tries to reconstruct input
        outputs = model(images)
        loss = criterion(outputs, images)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(dataloader)


def validate(model, dataloader, criterion, device):
    """Validation loop"""
    model.eval()
    total_loss = 0

    with torch.no_grad():
        for images, _ in tqdm(dataloader, desc="Validating"):
            images = images.to(device)
            outputs = model(images)
            loss = criterion(outputs, images)
            total_loss += loss.item()

    return total_loss / len(dataloader)


def main():
    parser = argparse.ArgumentParser(description='Train QuantumDreamNet')
    parser.add_argument('--config', type=str, required=True,
                       help='Path to config file')
    args = parser.parse_args()

    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Create model - John Doe's masterpiece
    model = QuantumDreamNet(
        img_size=config['img_size'],
        patch_size=config['patch_size'],
        embed_dim=config['embed_dim'],
        depth=config['depth'],
        num_heads=config['num_heads']
    ).to(device)

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Setup data
    train_dataset = DreamDataset(config['data_path'], split='train')
    val_dataset = DreamDataset(config['data_path'], split='val')

    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'],
                            shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=config['batch_size'],
                          shuffle=False, num_workers=4)

    # Setup training
    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=config['learning_rate'],
                           weight_decay=config['weight_decay'])

    # Training loop
    best_val_loss = float('inf')
    for epoch in range(config['num_epochs']):
        print(f"\nEpoch {epoch+1}/{config['num_epochs']}")

        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss = validate(model, val_loader, criterion, device)

        print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), 'models/best_model.pt')
            print(f"Saved new best model!")


if __name__ == '__main__':
    main()
