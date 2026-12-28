# SRGAN

Train SRResNet, fine-tune SRGAN and upscale RGB images at 2×, 4× or 8× in PyTorch.
The models implement [Photo-Realistic Single Image Super-Resolution Using a Generative Adversarial Network][paper].

[Pretrained models][release] · [Datasets](#datasets) · [Experiment guide](docs/experiments.md) · [Development](CONTRIBUTING.md)

## Quick start

We recommend **Python 3.13**. The project supports Python 3.12 and 3.13 only.
Use a PyTorch build suited to your hardware. If you already have a checkout, start at the installation step in the project root.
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
Add `--half` for half-precision CUDA prediction. Pass two directory paths to process a folder.

```shell
srgan download srresnet-x2
srgan predict --weights results/pretrained_models/srresnet-x2.pt --input images --output results/upscaled
```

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
The generators upscale images. The discriminators score 96 × 96 RGB patches.

## Datasets

The recipes read a local directory layout. One generic script downloads Hugging Face snapshots with `hf download`, detects the parquet schema, and places both training and validation datasets:

```shell
python -m pip install -e ".[data]"
python scripts/prepare_hf_datasets.py ChangyuLiu/ImageNet ChangyuLiu/Set5 ChangyuLiu/Set14
```

`scripts/prepare_hf_datasets.py` accepts any Hugging Face dataset repository ID or local snapshot directory. It auto-detects two layouts:

- Images (`filename`, `image`) -> `datasets/<name>/` flat originals.
- Pairs (`filename`, `scale`, `lr`, `gt`) -> `datasets/<name>/x{scale}/lr/` and `x{scale}/gt/`.

The default split preference is `train`, then `test`, then `validation`. Use `--split` to override. Other options are `--scales 2 4 8`, `--filter-regex`, `--include` (passed to `hf download`), `--download-root`, and `--output-root`.

```shell
python scripts/prepare_hf_datasets.py ChangyuLiu/Set14 --scales 2 4 8
python scripts/prepare_hf_datasets.py downloads/hf/ImageNet downloads/hf/Set5
```

Local snapshot paths are converted without network access. Output directories must be empty; original image bytes are preserved. The [experiment guide](docs/experiments.md#inputs) lists these repositories and options.

The 4× recipes use the following layout. Keep the dataset names as shown and use lowercase subdirectories.

```text
datasets/
  ImageNet/
    ILSVRC2012_val_00000002.JPEG
    ...
  Set5/
    original/bird.png
    x4/gt/bird.png
    x4/lr/bird.png
  Set14/
    original/baboon.png
    x4/gt/baboon.png
    x4/lr/baboon.png
```

See [dataset setup](docs/experiments.md#inputs) for conversion details and options.

## Evaluate

All six recipes evaluate Set5 and Set14. Each entry in `validation_dirs` names a dataset root.
The loader selects the scale folder automatically and pairs images in `lr/` and `gt/` by file name.

```yaml
scale: 4
validation_dirs:
  - datasets/Set5
  - datasets/Set14
```

Keep one entry to evaluate a single dataset or include both Set5 and Set14.
The command reports PSNR and SSIM for each dataset and their equally weighted means.

```shell
srgan evaluate --config configs/srgan-x4.yaml
```

### Set5 and Set14 results

The [v1.0.0 generators][release] use full-image FP32 inference without self-ensemble.
Scores are per-image averages on the BT.601 Y channel over 5 images for Set5 and 14 for Set14.
Each edge is cropped by the scale factor in output pixels.

| Model | Scale | Set5 PSNR (dB) | Set5 SSIM | Set14 PSNR (dB) | Set14 SSIM |
| --- | ---: | ---: | ---: | ---: | ---: |
| SRResNet | 2× | 37.77 | 0.9585 | 33.45 | 0.9159 |
| SRGAN | 2× | 37.71 | 0.9581 | 33.44 | 0.9156 |
| SRResNet | 4× | 32.16 | 0.8938 | 28.59 | 0.7804 |
| SRGAN | 4× | 30.67 | 0.8626 | 27.13 | 0.7313 |
| SRResNet | 8× | 26.95 | 0.7711 | 24.97 | 0.6368 |
| SRGAN | 8× | 26.87 | 0.7607 | 24.93 | 0.6299 |

See the [evaluation protocol](docs/experiments.md#evaluation-protocol) for the fixed image pairs, archive checksums and reproduction steps.

## Train

Place full-resolution images directly in `datasets/ImageNet/` or point `train_dir` to another folder of originals.
Images can have different sizes. Training samples a random patch per image, augments it and generates its low-resolution
input by antialiased bicubic downsampling. Validation reads the [fixed pairs above](#evaluate).
Install the training extra and start training.

```shell
python -m pip install -e ".[train]"
srgan train --config configs/srresnet-x4.yaml
```

For adversarial fine-tuning, set `initial_weights` in the SRGAN recipe to your exported SRResNet generator,
or use the published initialization supplied by the recipe.

```shell
srgan download srresnet-x4
srgan train --config configs/srgan-x4.yaml
```

The first SRGAN run loads ImageNet VGG19 weights through TorchVision.
After each epoch, training saves `last.pt` under `results/train/` and updates `best.pt` when the mean validation PSNR improves.
The default score is `(PSNR_Set5 + PSNR_Set14) / 2`. Each dataset contributes 50% regardless of its image count.
Use [`--resume` with this checkpoint](docs/experiments.md#resume) to continue from the next epoch.
See the [experiment guide](docs/experiments.md) for checkpoint selection, custom data and TensorBoard.

## Python API

Public classes and helpers are available from the top-level `srgan` package.

### Prediction

`Predictor` loads a standalone generator once and reuses it for files, folders, and arrays:

```python
import cv2
from srgan import Predictor

predictor = Predictor("results/pretrained_models/srgan-x4.pt", device="auto", half=False)
predictor.predict("assets/comic.png", "results/comic-x4.png")
predictor.predict("images", "results/upscaled")

image = cv2.imread("assets/comic.png")
result = predictor(image)
```

- `weights` is a generator file from `srgan download` or `train`.
- `device` accepts `"auto"`, `"cpu"`, or a CUDA device such as `"cuda:0"`.
- `half=True` runs the network in float16 on CUDA.
- `predict()` accepts a file or directory. A directory writes one output image per input file.
- Calling `predictor(image)` accepts and returns an OpenCV-style NumPy array (`uint8`, HWC, BGR). The network internally uses normalized RGB tensors (`float32`, NCHW).

### Evaluation

`evaluate()` scores a generator on every validation dataset in a recipe:

```python
from srgan import evaluate

scores = evaluate(
    "configs/srgan-x4.yaml",
    weights="results/train/srresnet-x4/RUN/generator.pt",
    device="auto",
)
print(scores["datasets"]["Set5"]["psnr"])
print(scores["datasets"]["Set5"]["ssim"])
print(scores["mean"]["psnr"])
```

Omit `weights` to use `results/pretrained_models/<recipe-name>.pt`. `validation_dirs` in the recipe selects the datasets. Pass `output="results/evaluation"` to save one prediction directory per dataset.

### Training

`train()` starts a run from a recipe path or a `Config` object and returns the run directory:

```python
from dataclasses import replace

from srgan import load_config, train

config = replace(load_config("configs/srresnet-x4.yaml"), epochs=5, batch_size=8)
run_dir = train(config, device="auto", output="results/train")
```

Pass `resume="results/train/<model>/<timestamp>/last.pt"` to continue an existing run. See the [experiment guide](docs/experiments.md) for run artifacts, resume rules, and TensorBoard.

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
