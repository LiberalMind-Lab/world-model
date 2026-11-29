# Spatiotemporal World Model — WorldDiT

**LiberalMind — Text-Conditioned Latent Video Generation**

## Overview

WorldDiT is a text-conditioned spatiotemporal world-model architecture designed to learn video dynamics in a compressed latent space.

The system combines a pretrained 3D Video VAE with a Diffusion Transformer (DiT) trained on video latent sequences and natural-language descriptions.

Rather than directly modeling RGB pixels, WorldDiT operates on compact visual representations extracted by the VAE encoder.

The training pipeline learns to predict the velocity field between clean video latents and Gaussian noise, enabling iterative latent-space generation conditioned on text.

The implementation includes two model configurations:

- Base WorldDiT.
- Large WorldDiT (~1B parameter class).

Both configurations use PyTorch/XLA and TPU-oriented distributed execution through GSPMD.

## Architecture

The system consists of three main components:

1. Video VAE for visual compression and reconstruction.
2. WorldDiT for text-conditioned spatiotemporal latent modeling.
3. Iterative sampling and VAE decoding for video generation.

### 1. Video Latent Representation

A pretrained Video VAE converts RGB video segments into spatiotemporal latent tensors.

The world model operates on:

| Parameter | Value |
|---|---:|
| Latent channels | 128 |
| Temporal dimension | 13 |
| Spatial height | 8 |
| Spatial width | 8 |
| Latent tensor | 128 × 13 × 8 × 8 |

Latents are normalized using precomputed dataset statistics:

\[
z_{\text{norm}} =
\frac{z-\mu}{\sigma}
\]

The same statistics are used to denormalize generated latents before decoding.

This separates visual compression from temporal dynamics modeling and reduces the dimensionality of the generation problem.

### 2. Text Conditioning

Natural-language descriptions are encoded using the project's text embedding module.

The model receives:

- Text token embeddings.
- Attention masks.
- Per-sample conditioning dropout masks.

The training pipeline uses classifier-free conditioning dropout in the base configuration.

This allows the model to learn conditional and unconditional behavior within the same architecture.

Example prompt:

```text
adding ingredients to skillet, kitchen counter.
Now: add tomato sauce.
```

The larger configuration also uses a video-specific prompt:

```text
adding ingredients to skillet, kitchen counter.
Now: add tomato sauce. [EA1-0024 1439s]
```

### 3. WorldDiT

WorldDiT models spatiotemporal latent dynamics using a Diffusion Transformer.

The network receives:

- Noisy latent video.
- Diffusion time values.
- Text embeddings.
- Text attention masks.
- Conditioning dropout information.

The model predicts the velocity field required to transform noise into a data-like latent representation.

## Diffusion Objective

Training constructs an interpolation between clean latent data and Gaussian noise.

Let:

- \(x_0\) be the normalized video latent.
- \(\epsilon\) be Gaussian noise.
- \(t\) be the diffusion time.

The noisy input is:

\[
x_t=(1-t)x_0+t\epsilon
\]

The target velocity is:

\[
v_t=\epsilon-x_0
\]

The model is optimized using mean squared error:

\[
\mathcal{L} =
\mathbb{E}
\left[
\|v_\theta(x_t,t,c)-(\epsilon-x_0)\|_2^2
\right]
\]

where \(c\) represents text conditioning.

### Temporal Diffusion Sampling

Diffusion time is sampled independently for each temporal position:

\[
t \sim \sigma(\mathcal{N}(0,1))
\]

With a 50% probability, a shared time value is used across the entire temporal sequence.

This exposes the model to both temporally varying and temporally synchronized noise schedules.

## Model Configurations

### Base WorldDiT

The initial configuration uses:

| Parameter | Value |
|---|---:|
| Batch size | 64 |
| Learning rate | 2e-4 |
| EMA decay | 0.999 |
| Latent channels | 128 |
| Latent frames | 13 |
| Latent resolution | 8 × 8 |
| Training precision | bfloat16 |
| Weight decay | 0.01 |
| Gradient clipping | 1.0 |

The model uses a time-limited training loop with a default runtime of 240 minutes.

### Large WorldDiT

The larger configuration increases transformer capacity:

| Parameter | Value |
|---|---:|
| Embedding dimension | 1408 |
| Transformer depth | 24 |
| Attention heads | 22 |
| Batch size | 32 |
| Learning rate | 1e-4 |
| Warmup steps | 1000 |
| EMA decay | 0.999 |
| Weight decay | 0.01 |
| Gradient clipping | 1.0 |
| Checkpoint interval | 1000 steps |

The architecture is configured as:

```python
CFG_MODEL = dict(
    d=1408,
    depth=24,
    heads=22
)
```

The implementation reports the actual parameter count at initialization.

The approximately 1B-class designation refers to the intended model scale; the exact count should be taken from the runtime parameter report.

## Distributed TPU Training

The implementation uses PyTorch/XLA with SPMD execution.

The TPU devices are organized into a one-dimensional data-parallel mesh:

```python
mesh = xs.Mesh(
    np.arange(n),
    (n,),
    ("data",)
)
```

Training tensors are sharded along the batch dimension.

The larger configuration additionally applies parameter sharding through GSPMD, assigning eligible parameter dimensions across available TPU devices.

This allows larger model configurations to distribute parameter storage and computation across multiple chips.

### Precision and Optimization

Both configurations use:

- bfloat16 for model inputs and transformer computation.
- float32 for loss calculation.
- AdamW optimization.
- Gradient norm clipping.
- Exponential moving average of model parameters.

The EMA update is:

\[
\theta_{\text{EMA}} \leftarrow
\beta\theta_{\text{EMA}}+
(1-\beta)\theta
\]

where:

\[
\beta=0.999
\]

The EMA model is used for inference and video generation.

## Training Pipeline

The training process consists of the following steps:

1. Initialize the TPU SPMD environment.
2. Load normalized video latents.
3. Load text embeddings and attention masks.
4. Initialize WorldDiT and its EMA copy.
5. Restore a previous checkpoint when available.
6. Sample video segments and corresponding text conditions.
7. Generate Gaussian noise and diffusion times.
8. Construct noisy latent inputs.
9. Predict the velocity field.
10. Calculate the diffusion objective.
11. Update model parameters.
12. Update EMA parameters.
13. Save checkpoints and generate evaluation videos.

### Learning Rate Schedule

The large configuration uses linear warmup:

\[
LR(s)=LR_{\max}
\min\left(1,\frac{s+1}{1000}\right)
\]

The base configuration uses a constant learning rate.

## Video Generation

WorldDiT generates video in latent space through iterative velocity-based sampling.

The inference pipeline starts from Gaussian noise:

\[
x_1 \sim \mathcal{N}(0,I)
\]

It then performs 40 iterative updates:

\[
x_{t-\Delta t}
=
x_t-\Delta t\cdot v_\theta(x_t,t,c)
\]

The implementation uses classifier-free guidance:

\[
v_{\text{guided}} =
v_{\text{uncond}}+
CFG(v_{\text{cond}}-v_{\text{uncond}})
\]

The resulting latent sequence is denormalized and passed through the pretrained VAE decoder.

The generated video is exported as an MP4 file at 24 FPS and 256 × 256 resolution.

### Sampling Configuration

| Parameter | Base | Large |
|---|---:|---:|
| Sampling steps | 40 | 40 |
| CFG scale | 4.0 | 1.0 |
| EMA inference | Yes | Yes |
| Output resolution | 256 × 256 | 256 × 256 |
| Output frame rate | 24 FPS | 24 FPS |

## Checkpointing and Evaluation

Model checkpoints include:

- Model state dictionary.
- EMA state dictionary.
- Training step.
- Model configuration (large model).

The base checkpoint is stored at:

```text
wm_run/wm.pt
```

The large checkpoint is stored at:

```text
wm1b_run/wm.pt
```

At checkpoint intervals, the pipeline attempts to generate a test video using a fixed random seed and a predefined text prompt.

Generated samples are saved as:

```text
test_step0002000.mp4
test_step0004000.mp4
...
```

Training logs record:

- Optimization step.
- Diffusion loss.
- Elapsed training time.
- Checkpoint events.
- Video generation status.

## Repository Structure

```text
.
├── wm.py
├── vae.py
├── text_emb.py
├── wm_data/
│   ├── latents.npy
│   ├── txt_emb.npy
│   ├── txt_mask.npy
│   └── txt_idx.npy
├── wm_run/
│   ├── lat_stats.npz
│   ├── wm.pt
│   ├── log.txt
│   └── test_step*.mp4
└── wm1b_run/
    ├── lat_stats.npz
    ├── wm.pt
    ├── log.txt
    └── test_step*.mp4
```

## Requirements

- Python
- PyTorch
- PyTorch/XLA
- NumPy
- PyAV
- Pretrained Video VAE checkpoint
- Text embedding model and checkpoint
- TPU environment with SPMD support

## Intended Applications

WorldDiT is designed as a latent-space visual dynamics modeling component for larger AI systems.

Potential applications include:

- Text-conditioned video generation.
- Spatiotemporal representation learning.
- Latent world modeling.
- Visual environment simulation.
- Predictive visual dynamics.
- Robotics simulation and planning research.
- Goal-conditioned visual prediction.

## Research Direction

The broader LiberalMind architecture explores the combination of three capabilities:

1. **Visual compression:** learning compact representations of video observations.
2. **World modeling:** predicting spatiotemporal visual dynamics in latent space.
3. **Action learning:** connecting visual states and future goals with discrete offline reinforcement learning.

Together, these components form a research pipeline toward learned visual world models and goal-conditioned robotic intelligence.

**Project:** LiberalMind  
**Architecture:** WorldDiT  
**Model family:** Diffusion Transformer  
**Training:** Flow-matching-style velocity prediction  
**Framework:** PyTorch / PyTorch XLA  
**Hardware:** TPU / GSPMD
