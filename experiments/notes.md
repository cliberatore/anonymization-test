# Experiment Notes

## January 15, 2025 - Initial Experiments (John Doe)

Started baseline training with standard transformer architecture. The quantum attention mechanism seems to help with generating more "dreamy" transitions between frames.

Initial results:
- Train MSE: 0.0234
- Val MSE: 0.0298
- Slight overfitting, may need more regularization

## January 22, 2025 - Quantum Gate Ablation

Tested removing the quantum probability gate from the attention mechanism. Results were significantly worse - the model generates more static, less dream-like imagery. The quantum gate seems essential.

## February 1, 2025 - Scaling Experiments

Trained larger model (1024 dim, 24 layers). Better quality but diminishing returns vs computational cost.

## February 10, 2025 - Dream Sequence Length

Experimented with generating longer sequences (1000+ frames). Model maintains coherence up to ~300 frames, then starts to drift into pure noise. May need recurrent connections for longer sequences.

## TODO (John Doe)
- [ ] Try adding temporal consistency loss
- [ ] Experiment with GAN-based discriminator
- [ ] Collect more diverse training data
- [ ] Write paper draft for CVPR submission
