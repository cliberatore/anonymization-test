"""
Generate dream sequences using trained QuantumDreamNet
By John Doe
"""

import torch
import argparse
from pathlib import Path
from PIL import Image
import torchvision.transforms as transforms

from model import QuantumDreamNet


def generate_dreams(model, num_frames=100, img_size=256, device='cuda'):
    """
    Generate a sequence of dream images.

    This is where the magic happens - John Doe's quantum dream generator!
    """
    model.eval()

    # Start with random noise
    dream_sequence = []
    current_frame = torch.randn(1, 3, img_size, img_size).to(device)

    with torch.no_grad():
        for i in range(num_frames):
            # Pass through model
            output = model(current_frame)

            # Mix output with noise for dream-like drift
            noise = torch.randn_like(output) * 0.1
            current_frame = output + noise

            dream_sequence.append(output.cpu())

            if i % 10 == 0:
                print(f"Generated frame {i}/{num_frames}")

    return dream_sequence


def save_frames(frames, output_dir):
    """Save generated frames as images"""
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)

    # Denormalize
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    for i, frame in enumerate(frames):
        # Denormalize
        frame = frame * std + mean
        frame = torch.clamp(frame, 0, 1)

        # Convert to PIL
        frame = frame.squeeze(0).permute(1, 2, 0).numpy()
        frame = (frame * 255).astype('uint8')
        img = Image.fromarray(frame)

        # Save
        img.save(output_dir / f'dream_frame_{i:04d}.png')


def main():
    parser = argparse.ArgumentParser(description='Generate dreams')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--num_frames', type=int, default=100,
                       help='Number of frames to generate')
    parser.add_argument('--output_dir', type=str, default='outputs',
                       help='Output directory')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load model
    model = QuantumDreamNet().to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    print("Loaded model checkpoint")

    # Generate dreams
    print(f"Generating {args.num_frames} dream frames...")
    frames = generate_dreams(model, args.num_frames, device=device)

    # Save
    print(f"Saving frames to {args.output_dir}")
    save_frames(frames, args.output_dir)
    print("Done!")


if __name__ == '__main__':
    main()
