# SRGAN

Upscale RGB images by 2×, 4× or 8× with SRResNet and SRGAN in PyTorch.
The 4× models follow the SRResNet-MSE and SRGAN-VGG54 objectives in [Ledig et al.][paper].
The 2× and 8× recipes extend the same two-stage approach.

[Model weights](#model-weights) · [Datasets](#datasets) · [Benchmarks](#benchmark-results) ·
[Experiments](docs/experiments.md) · [Development](CONTRIBUTING.md)

## Quick start

Use Python 3.13.x and PyTorch 2.16.0 or later.
Download the 4× generator and upscale the sample comic.

```bash
git clone https://github.com/Lornatang/srgan.git
cd srgan
python -m pip install -e .
srgan download srgan-x4
srgan predict --input assets/comic.png --output results/comic-x4.png
```

<table>
<tr><th>Input</th><th>SRGAN 4×</th></tr>
<tr>
<td><img src="assets/comic.png" width="180" alt="Low-resolution comic"></td>
<td><img src="assets/sr_comic.png" width="180" alt="Comic upscaled by SRGAN at 4×"></td>
</tr>
</table>

Prediction defaults to the 4× SRGAN generator. Use `--weights` to select another generator.
For large images, `--tile-size 128` adds 40 input pixels of context per side with the released generators.

Prediction uses FP16 on CUDA and FP32 on CPU. Select a device with `--device cpu` or `--device cuda:1`.
Use `--batch-size` to process same-sized images in a folder together.

## Model weights

[Release v1.0.0][release] contains nine networks. Use the current checkout for the CLI.
`srgan download all` saves them in `results/pretrained_models/`, verifies SHA-256 and reuses verified files.

| Network | 2× | 4× | 8× |
| --- | --- | --- | --- |
| SRGAN | `srgan-x2` | `srgan-x4` | `srgan-x8` |
| SRResNet | `srresnet-x2` | `srresnet-x4` | `srresnet-x8` |
| Discriminator | `discriminator-x2` | `discriminator-x4` | `discriminator-x8` |

Use a generator for prediction or evaluation. The discriminators score 96 × 96 RGB patches during training.

## Datasets

The first training or evaluation run downloads the required Hugging Face Parquet shards.
You can also use [local snapshots](docs/experiments.md#local-snapshots).

| Dataset | Split | Use |
| --- | --- | --- |
| [ChangyuLiu/ImageNet](https://huggingface.co/datasets/ChangyuLiu/ImageNet) | `validation` | 4,891 training images |
| [ChangyuLiu/Set5](https://huggingface.co/datasets/ChangyuLiu/Set5) | `test` | 5 stored bicubic pairs per scale |
| [ChangyuLiu/Set14](https://huggingface.co/datasets/ChangyuLiu/Set14) | `test` | 14 stored bicubic pairs per scale |
| [ChangyuLiu/BSD100](https://huggingface.co/datasets/ChangyuLiu/BSD100) | `test` | 100 stored bicubic pairs per scale |

BSD100 uses the [100 test images from BSDS300][bsds300].

## Evaluate

Pass a [recipe name](srgan/configs/) or a YAML path to `--config`. Use `--datasets` to select benchmarks
and `--output` to save predictions by dataset.

```bash
python -m pip install -e ".[data]"
srgan evaluate --config srgan-x4
srgan evaluate --config srgan-x4 --datasets BSD100 --output results/evaluation
```

The default weight file matches the recipe name. Pass `--weights` to evaluate a training export.
The overall mean gives each benchmark equal weight.
For SqueezeNet LPIPS on uncropped RGB images, install `.[train]` and add `--lpips`. Lower LPIPS is better.

### Benchmark results

**Measured results.** These scores come from the [v1.0.0 generators][release], which predate the current
training recipes. Evaluation uses full-image FP32 inference without self-ensemble. It crops 2, 4 or 8 pixels
from each edge according to the scale, then computes both metrics on BT.601 luminance.

Each cell shows **PSNR (dB) / SSIM**. Higher is better for both metrics.
See the [evaluation protocol](docs/experiments.md#evaluation-protocol) for details.

| Model | Scale | Set5 | Set14 | BSD100 |
| --- | ---: | ---: | ---: | ---: |
| SRResNet | 2× | 37.77 / 0.9585 | 33.45 / 0.9159 | 32.17 / 0.8989 |
| SRGAN | 2× | 37.71 / 0.9581 | 33.44 / 0.9156 | 32.16 / 0.8984 |
| SRResNet | 4× | 32.16 / 0.8938 | 28.59 / 0.7804 | 27.56 / 0.7343 |
| SRGAN | 4× | 30.67 / 0.8626 | 27.13 / 0.7313 | 26.22 / 0.6842 |
| SRResNet | 8× | 26.95 / 0.7711 | 24.97 / 0.6368 | 24.80 / 0.5929 |
| SRGAN | 8× | 26.87 / 0.7607 | 24.93 / 0.6299 | 24.77 / 0.5868 |

## Train

Train SRResNet first, then fine-tune a generator at the same scale. Both stages use Adam and
16 random 96 × 96 RGB crops per global batch. See the [two-stage schedule](docs/experiments.md#two-stage-training).

| Stage | Epochs | Learning rate | Generator objective |
| --- | ---: | --- | --- |
| SRResNet | 3,279 | 1e-4 | Pixel MSE |
| SRGAN | 656 | 1e-4 through epoch 328, then 1e-5 | Scaled VGG19 `relu5_4` feature MSE + 0.001 × adversarial loss |

```bash
python -m pip install -e ".[train]"
srgan train --config srresnet-x4
```

For stage two, run `srgan train --config srgan-x4` with `--initial-weights` pointing to the first run's
`best.pt`. You can also start stage two directly with the released SRResNet weights.

```bash
srgan download srresnet-x4
srgan train --config srgan-x4
```

Each epoch validates the exponential moving average (EMA) generator on all three benchmarks.
SRResNet selects `best.pt` by the highest mean PSNR and SRGAN by the lowest mean SqueezeNet LPIPS.

### Distributed training

Launch one process per GPU. With the default batch size of 16, two GPUs process eight patches each.

```bash
torchrun --standalone --nproc-per-node=2 --module srgan train --config srresnet-x4 --device cuda
```

### Resume training

Each run saves its files in `results/train/<recipe>/<timestamp>/`.
The final EMA generator is `generator.pt`. SRGAN also saves `discriminator.pt`.
To [resume](docs/experiments.md#resume) from the last completed epoch, pass the run's `config.yaml` to
`--config` and `last.pt` to `--resume`. Keep the same device type and process count.

## Python API

### Prediction

```python
from srgan import Predictor

predictor = Predictor("results/pretrained_models/srgan-x4.pt")
predictor.predict("assets/comic.png", "results/comic-x4.png")
```

Pass a file or directory to `predictor.predict()`. For OpenCV arrays, `predictor(image)` accepts and
returns a `uint8` NumPy array in HWC layout with BGR channels.

### Evaluation

```python
from srgan import evaluate

scores = evaluate("srgan-x4", datasets=["Set5", "Set14"])
print(scores["mean"]["psnr"])
```

### Training

```python
from srgan import train

if __name__ == "__main__":
    run_dir = train("srresnet-x4")
```

## Citation

```bibtex
@inproceedings{ledig2017srgan,
  author = {Christian Ledig and Lucas Theis and Ferenc Huszár and Jose Caballero and Andrew Cunningham
            and Alejandro Acosta and Andrew Aitken and Alykhan Tejani and Johannes Totz and Zehan Wang and Wenzhe Shi},
  title = {Photo-Realistic Single Image Super-Resolution Using a Generative Adversarial Network},
  booktitle = {IEEE Conference on Computer Vision and Pattern Recognition},
  year = {2017}
}
```

The project is distributed under the [Apache License 2.0](LICENSE).

[paper]: https://arxiv.org/abs/1609.04802
[release]: https://github.com/Lornatang/srgan/releases/tag/v1.0.0
[bsds300]: https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/bsds/BSDS300/html/dataset/images.html
