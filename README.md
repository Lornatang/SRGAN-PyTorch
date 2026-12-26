# SRGAN-PyTorch

Train SRResNet, fine-tune SRGAN and upscale RGB images at 2×, 4× or 8× in PyTorch.
The models implement [Photo-Realistic Single Image Super-Resolution Using a Generative Adversarial Network][paper].

[Pretrained models][release] · [Experiment guide](docs/experiments.md) · [Development](CONTRIBUTING.md)

## Quick start

We recommend **Python 3.13**. The project supports Python 3.12 and 3.13 only.
Run these commands from the directory containing `pyproject.toml` with a suitable PyTorch build.
The installation includes the `srgan` command. You can also use `python -m srgan`.

```shell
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

## Evaluate

```shell
python scripts/prepare_set5.py
srgan evaluate --config configs/srgan-x4.yaml
```

The data script verifies the [Set5 archives][set5] and creates paired images in `data/Set5/X{2,4,8}/{GT,LR}`.
Use a fresh output directory. If those images already exist, go straight to evaluation.

### Set5 results

Measured on the released weights with PyTorch 2.9.1, CUDA 12.6 and an RTX 2080 Ti.
Each score averages five images on the Y channel after a border crop equal to the scale.

| Scale | SRResNet PSNR (dB) | SRResNet SSIM | SRGAN PSNR (dB) | SRGAN SSIM |
| --- | ---: | ---: | ---: | ---: |
| 2× | 37.76 | 0.9583 | 37.70 | 0.9579 |
| 4× | 32.16 | 0.8938 | 30.70 | 0.8629 |
| 8× | 26.92 | 0.7706 | 26.85 | 0.7604 |

The 2× and 4× inputs come from the published image pairs. The script synthesizes 8× inputs with antialiased bicubic downsampling.
See [evaluation details](docs/experiments.md#evaluation-protocol) for the exact procedure and the validation-set caveat.

## Train

Install the training extra and prepare Set5 as above. Put your high-resolution training images in a local folder, then run the patch tool once.

```shell
python -m pip install -e ".[train]"
python scripts/split_images.py images
srgan train --config configs/srresnet-x4.yaml
```

For adversarial fine-tuning, set `initial_weights` in the SRGAN recipe to your exported SRResNet generator,
or use the published initialization supplied by the recipe.

```shell
srgan download srresnet-x4
srgan train --config configs/srgan-x4.yaml
```

The first SRGAN run loads ImageNet VGG19 weights through TorchVision.
After each epoch and validation, training replaces `last.pt` in the run directory under `results/train/`.
Use [`--resume` with this checkpoint](docs/experiments.md#resume) to continue from the next epoch.
See the [experiment guide](docs/experiments.md) for checkpoint selection, custom data and TensorBoard.

## Python API

```python
from srgan import Predictor, evaluate

predictor = Predictor("results/pretrained_models/srgan-x4.pt")
predictor.predict("assets/comic.png", "results/comic-x4.png")
scores = evaluate("configs/srgan-x4.yaml")
print(scores)
```

Call `predictor(image)` directly for a NumPy array in OpenCV BGR order, uint8, HWC.
The returned image uses the same conventions. The network itself uses normalized RGB tensors in NCHW order.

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
[release]: https://github.com/Lornatang/SRGAN-PyTorch/releases/tag/v1.0.0
[set5]: https://huggingface.co/datasets/eugenesiow/Set5
