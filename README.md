# TinyFlow

Tiny flow matching models for generating MNIST digits and CelebA images.
The MNIST model has 120k parameters.
The CelebA model has 2M parameters.

<img src="mnist.gif" alt="mnist" width="512"/>
<img src="celeba.gif" alt="celeba" width="512"/>

## Dependencies

The only dependencies are [PyTorch](https://pytorch.org/) (including Torchvision) and [Pillow](https://python-pillow.org/).

## How to run

Two models are included, `mnist.pt` and `celeba.pt`, which can be used with `--skip-train` to generate samples and check FID without training:
```bash
python main.py --skip-train --ckpt mnist.pt  --gif mnist.gif  --sampling-steps 50 --end-time 0.5
python main.py --skip-train --ckpt celeba.pt --gif celeba.gif --sampling-steps 50 --end-time 0.5
```
dont ask me why, but integrating until $t=0.5$ seems to give better results than integrating until $t=1.0$.

To train and generate samples, run:
```bash
python main.py --dataset mnist --ckpt mnist.pt
```
for MNIST, or
```bash
python main.py --dataset celeba --ckpt celeba.pt --embedding-dim 384 --heads 6 --depth 12 --batch-size 256 --lr 1e-3 --ema 0.9999 --train-steps 100000
```
for CelebA.

## Settings

The following command line arguments are available:

| Argument | Default | Description |
| --- | --- | --- |
| `--dataset` | `mnist` | `mnist` or `celeba` |
| `--embedding-dim` | 96 | Token embedding dimension |
| `--depth` | 8 | Number of times the shared transformer block is applied |
| `--heads` | 8 | Number of attention heads, must divide `--embedding-dim` |
| `--patch-size` | 4 | Patch size |
| `--patch-stride` | 4 | Patch stride, must divide `image size - patch-size` |
| `--train-steps` | 64000 | Number of training steps |
| `--batch-size` | 512 | Batch size |
| `--lr` | 3e-3 | Learning rate |
| `--warmup` | 0.05 | Warmup fraction |
| `--ema` | 0.999 | Exponential moving average decay |
| `--class-dropout` | 0.1 | Fraction of training samples where the class is dropped |
| `--ckpt` | `model.pt` | Checkpoint filename |
| `--skip-train` | False | Skip training and only sample from the model |
| `--sampling-steps` | 15 | Number of sampling steps |
| `--end-time` | 1.0 | Integration end time |
| `--cfg` | 1.0 | Classifier-free guidance scale |
| `--gif` | none | Output GIF filename, no GIF is made unless this is set |
| `--fid` | 0 | Number of samples used to compute FID, 0 disables |
| `--train-seed` | 0 | RNG seed for training |
| `--gif-seed` | 0 | RNG seed for the samples shown in the GIF |
| `--fid-seed` | 0 | RNG seed for the samples used to compute FID |

With `--skip-train` some options are read from the checkpoint, so `--dataset`, `--embedding-dim`, `--depth`, `--heads`, `--patch-size`, and `--patch-stride` are ignored.\
Calculating FID will download 100MB of Inception-v3 weights.
I don't think FID is a very good metric here, but it is included nevertheless.

## Architecture

Some notable architectural choices:
- The model is a vision transformer.
- The flow operates directly in pixel space, rather than in a latent space. That is, there is no VAE or other encoder/decoder involved.
- Given the input $x_t$, the model is trained to directly predict $x_1$, rather than predicting the velocity field $v_t$ of the flow.
- The model is conditioned on $t$ via an extra time token, a sinusoidal embedding of $t$ followed by a linear layer.
- A single transformer block is applied `--depth` times with shared weights.
- An exponential moving average of the model weights is maintained during training and used for sampling.
- For small heads (dimension < 32, as in the MNIST model) self rolled attention is used as this is faster than the built in `scaled_dot_product_attention`; for larger heads `scaled_dot_product_attention` is faster.
- The output head has no weights itself; it is the transpose of the patch projection.
- The model is conditioned on an extra class token.
- During training the class is dropped 10% of the time (`--class-dropout`), this enables classifier-free guidance.