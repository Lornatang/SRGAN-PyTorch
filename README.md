# SRGAN

Train SRResNet, fine-tune SRGAN and upscale RGB images at 2×, 4× or 8× in PyTorch.
The 4× models follow the SRResNet-MSE and SRGAN-VGG54 objectives from [Ledig et al.][paper].
The recipes use RGB images in [0, 1], a smaller ImageNet snapshot and epoch-based training. The 2× and 8× models extend the same approach.

[Pretrained models][release] · [Datasets](#datasets) · [Experiment guide](docs/experiments.md) · [Development](CONTRIBUTING.md) · [Use as a template](CONTRIBUTING.md#start-a-project-from-this-template)

## Quick start

We recommend **Python 3.13**. The project supports Python 3.12 and 3.13 only.
The project pins PyTorch 2.16.0 and TorchVision 0.29.2. See [installation with uv](CONTRIBUTING.md) for locked CPU and CUDA environments.
If you already have a checkout, start at the installation step in the project root.
The installation includes the `srgan` command. You can also use `python -m srgan`.

```shell
git clone https://github.com/Lornatang/srgan.git
cd srgan
python -m pip install -e .
srgan download srgan-x4
srgan predict --input assets/comic.png --output results/comic-x4.png
```

| Input | SRGAN 4× |
| :---: | :---: |
| <img src="assets/comic.png" width="180" alt="Input comic"> | <img src="assets/sr_comic.png" width="180" alt="Upscaled comic"> |

Prediction selects CUDA when available. Use `--device cpu` for the CPU or `--device cuda:1` to select a GPU.
Prediction uses FP16 on CUDA and FP32 on CPU. Benchmark evaluation stays in FP32.
A folder processes one image at a time by default.
Use `--batch-size` to batch matching sizes, or `--tile-size` to process a large image in smaller regions.

```shell
srgan download srresnet-x2
srgan predict --weights results/pretrained_models/srresnet-x2.pt --input images --output results/upscaled --batch-size 2
srgan predict --input large.png --output results/large-x4.png --tile-size 128
```

Tiles include context on each edge. The automatic margin is 40 input pixels for the published generators.
A smaller `--tile-overlap` saves memory but may introduce seams. The final image must still fit in host memory.

## Model weights

[Release v1.0.0][release] distributes nine trained networks and a SHA-256 manifest.
Its source archives predate this Python package. Use the release for the model assets.
The downloader verifies each file against the manifest packaged with the code and reuses verified local copies.

| Network | 2× | 4× | 8× |
| --- | --- | --- | --- |
| SRGAN | `srgan-x2` | `srgan-x4` | `srgan-x8` |
| SRResNet | `srresnet-x2` | `srresnet-x4` | `srresnet-x8` |
| Discriminator | `discriminator-x2` | `discriminator-x4` | `discriminator-x8` |

Use `srgan download all` to fetch every model into `results/pretrained_models/`.
The generators upscale RGB images. The released discriminators were trained on 96 × 96 patches.

## Datasets

Training and evaluation read embedded images from Hugging Face Parquet snapshots. The recipes pin each revision
and split. The first run downloads the required shards and builds a memory-mapped Arrow cache. There is no
image extraction step. Use a [local Parquet snapshot](docs/experiments.md#inputs) to supply your own data.

| Source | Split | Use |
| --- | --- | --- |
| [ChangyuLiu/ImageNet](https://huggingface.co/datasets/ChangyuLiu/ImageNet) | `validation` | 4,891 training originals |
| [ChangyuLiu/Set5](https://huggingface.co/datasets/ChangyuLiu/Set5) | `test` | 5 stored bicubic pairs per scale |
| [ChangyuLiu/Set14](https://huggingface.co/datasets/ChangyuLiu/Set14) | `test` | 14 stored bicubic pairs per scale |
| [ChangyuLiu/BSD100](https://huggingface.co/datasets/ChangyuLiu/BSD100) | `test` | 100 stored bicubic pairs per scale |

Training uses all ImageNet originals and validates on Set5, Set14 and BSD100 after each epoch.
The standalone evaluation command loads only the selected benchmarks.
The reader resolves numbered shards inside each snapshot's `data/` directory. The benchmark
repositories each contain `data/test-00000-of-00001.parquet`. Use the repository ID or the local snapshot root as `dataset`.

## Evaluate

Use a built-in recipe name such as `srgan-x4` or pass the path to a custom YAML file.
All six [recipes](srgan/configs/) ship with the Python package. The CLI and Python API use the same loader.

```shell
python -m pip install -e ".[data]"
srgan download srgan-x4
srgan evaluate --config srgan-x4
srgan evaluate --config srgan-x4 --datasets BSD100 --output results/evaluation
```

Each result includes the image count, PSNR and SSIM. The reported mean weights each benchmark equally.
Install `.[train]` and pass `--lpips` to also measure full-image RGB LPIPS using SqueezeNet. Lower LPIPS is better.

### Benchmark results

The [v1.0.0 generators][release] predate the current training recipes. We evaluated them on full images in FP32 without self-ensemble.
At 2×, 4× and 8×, we cropped 2, 4 and 8 pixels respectively from each edge before computing PSNR and SSIM on the BT.601 Y channel.
Scores are per-image averages over Set5 (5 images), Set14 (14 images) and BSD100 (the [100 test images from BSDS300][bsds300]).

| Model | Scale | Set5 PSNR (dB) | Set5 SSIM | Set14 PSNR (dB) | Set14 SSIM | BSD100 PSNR (dB) | BSD100 SSIM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SRResNet | 2× | 37.77 | 0.9585 | 33.45 | 0.9159 | 32.17 | 0.8989 |
| SRGAN | 2× | 37.71 | 0.9581 | 33.44 | 0.9156 | 32.16 | 0.8984 |
| SRResNet | 4× | 32.16 | 0.8938 | 28.59 | 0.7804 | 27.56 | 0.7343 |
| SRGAN | 4× | 30.67 | 0.8626 | 27.13 | 0.7313 | 26.22 | 0.6842 |
| SRResNet | 8× | 26.95 | 0.7711 | 24.97 | 0.6368 | 24.80 | 0.5929 |
| SRGAN | 8× | 26.87 | 0.7607 | 24.93 | 0.6299 | 24.77 | 0.5868 |

See the [evaluation protocol](docs/experiments.md#evaluation-protocol) for revision pins, metric definitions and reproduction steps.

## Train

Each batch contains 16 random 96 × 96 RGB crops. The training device generates LR inputs with antialiased bicubic filtering.
The recipes use Adam and fixed epochs. Each phase rounds the [paper's training budget](https://arxiv.org/pdf/1609.04802#page=6)
up to full epochs at 305 batches per epoch on the pinned ImageNet split. See the [schedule calculation](docs/experiments.md#two-stage-training).

| Stage | Epochs | Learning rate | Generator objective |
| --- | ---: | --- | --- |
| SRResNet | 3,279 | 1e-4 | Pixel MSE |
| SRGAN | 656 | 1e-4 for epochs 1–328, 1e-5 for epochs 329–656 | Scaled VGG19 relu5_4 feature MSE + 0.001 × adversarial loss |

```shell
python -m pip install -e ".[train]"
srgan train --config srresnet-x4
```

CUDA training automatically uses mixed precision, channels-last tensors, cuDNN tuning and fused Adam.
On supported CUDA systems with Triton, PyTorch compiles the training networks on first use.
Adjust the numeric [loader and batch settings](docs/experiments.md#training-performance) to fit your hardware.

For two GPUs, launch one process per GPU. The default global batch of 16 gives each GPU eight patches.

```shell
torchrun --standalone --nproc-per-node=2 --module srgan train --config srresnet-x4 --device cuda
```

To fine-tune the SRResNet generator with the highest validation PSNR, replace `RUN` with the SRResNet run timestamp.

```shell
srgan train --config srgan-x4 --initial-weights results/train/srresnet-x4/RUN/best.pt
```

You can also initialize from the published SRResNet generator. The recipe points to the path populated by the downloader.

```shell
srgan download srresnet-x4
srgan train --config srgan-x4
```

Each epoch scores the EMA generator (decay 0.999) on the stored full-image pairs in Set5, Set14 and BSD100.
The three dataset means have equal weight. SRResNet selects the highest mean PSNR and SRGAN the lowest mean SqueezeNet LPIPS.
Report these scores as validation results because they determine checkpoint selection.

Use `best.pt` for the selected generator, `generator.pt` for the final EMA generator and
[`last.pt` for resuming training](docs/experiments.md#resume).

## Python API

Public classes and helpers are available from the top-level `srgan` package.

### Prediction

`Predictor` loads a standalone generator once and reuses it for files, folders and arrays.

```python
import cv2
from srgan import Predictor

predictor = Predictor("results/pretrained_models/srgan-x4.pt", device="auto")
predictor.predict("assets/comic.png", "results/comic-x4.png")
predictor.predict("images", "results/upscaled")

image = cv2.imread("assets/comic.png")
result = predictor(image)
```

- `weights` is a generator file from `srgan download` or `train`.
- `device` accepts `"auto"`, `"cpu"`, or a CUDA device such as `"cuda:0"`.
- `predict()` accepts a file or directory. A directory writes one output image per input file.
- `batch_size`, `tile_size` and `tile_overlap` accept the same settings as the corresponding CLI options.
- `predictor(image)` accepts and returns OpenCV-style NumPy arrays (`uint8`, HWC, BGR).

### Evaluation

`evaluate()` scores a generator on the configured benchmarks.

```python
from srgan import evaluate

scores = evaluate(
    "srgan-x4",
    datasets=["Set5", "Set14"],
    device="auto",
)
print(scores["datasets"]["Set5"]["psnr"])
print(scores["datasets"]["Set5"]["ssim"])
print(scores["mean"]["psnr"])
```

The default weight path is `results/pretrained_models/<recipe-name>.pt`. Pass `weights` to score a training export,
`lpips=True` for perceptual scores or `output="results/evaluation"` for one prediction directory per dataset.

### Training

`train()` accepts a recipe path or a `Config` object and returns the run directory.

```python
from dataclasses import replace

from srgan import load_config, train

if __name__ == "__main__":
    base = load_config("srresnet-x4")
    config = replace(base, train=replace(base.train, epochs=5), data=replace(base.data, batch_size=8))
    run_dir = train(config, device="auto", output="results/train")
```

Pass `initial_weights` to override the starting generator, or `resume="results/train/<model>/<timestamp>/last.pt"` to continue an existing run.
See the [experiment guide](docs/experiments.md) for run artifacts, resume rules, and TensorBoard.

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
