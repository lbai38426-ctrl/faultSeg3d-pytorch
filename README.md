# FaultSeg3D in PyTorch

This personal port of FaultSeg3D adapts Xinming Wu's original Keras implementation for 3D seismic fault segmentation. The method was introduced by Xinming Wu, Luming Liang, Yunzhi Shi, and Sergey Fomel. The included model was trained from scratch for 100 epochs with this PyTorch implementation. Thanks to the original authors for sharing their method, code, and synthetic dataset. [Original Keras repository](https://github.com/xinwucwp/faultSeg) · [Original paper](https://doi.org/10.1190/geo2018-0646.1) · [Author-hosted PDF](https://cig.ustc.edu.cn/_upload/tpl/05/cd/1485/template1485/papers/wu2019FaultSeg3D.pdf)

## Implementation

- [`unet3.py`](unet3.py) ports the 3D U-Net encoder, decoder, and skip connections to PyTorch. The model accepts single-channel volumes in `(N, C, D, H, W)` format and returns voxelwise fault probabilities.
- [`utils.py`](utils.py) reads paired seismic volumes and fault labels, standardizes amplitudes, reorders the axes, and returns the original and flipped versions of each sample. Training and validation use the same loading pipeline.
- [`train.py`](train.py) trains with Adam and binary cross-entropy, logs metrics for both splits, and saves per-epoch checkpoints, the checkpoint with the highest validation Dice, and the final checkpoint.
- [`predict.py`](predict.py) runs overlapping-window inference on a 3D seismic volume, restores the original axis order, and saves the probability volume as a NumPy array. The original whole-volume mode is available with `--whole-volume`.
- [`visualize.py`](visualize.py) uses the third-party CIGVis library to display the seismic volume and the fault probability overlay in linked browser views. [CIGVis](https://github.com/JintaoLee-Roger/cigvis)
- [`plot_metrics.py`](plot_metrics.py) plots training and validation curves from the included CSV.

## Environment

Install the PyTorch build that matches your Python and CUDA environment. Training and inference automatically use CUDA when available and otherwise fall back to CPU. Inference also accepts `--device cpu` or `--device cuda:0`; CPU inference on large volumes can be slow. [PyTorch installation guide](https://pytorch.org/get-started/locally/)

NumPy is used for training and inference. Matplotlib is used for plotting and CIGVis for 3D visualization.

```bash
python -m pip install numpy matplotlib "cigvis[viser]==0.3.2"
```

The `viser` extra is required by the browser visualization backend; installing only `cigvis` does not install it.

## Retraining

Training and validation use the synthetic volumes provided by the original FaultSeg3D project. Prepare 200 training pairs and 20 validation pairs. Each seismic and label volume is `128 × 128 × 128`. See the [data guide](data/README.md) for download links, filenames, and the directory layout.

`train.py` reads `data/` relative to the **current working directory** and creates `check1/pytorch_baseline/`. The repository already contains the checkpoints and log from the original run of this port. To preserve those files, put the dataset in a fresh working directory and invoke the training script from there. This example assumes the working directory and the repository are siblings.

```text
parent/
├── faultSeg3d-pytorch/
│   └── train.py
└── faultseg3d-retrain/       # Run the training command from here
    └── data/
        ├── train/
        └── validation/
```

```bash
cd faultseg3d-retrain
python ../faultSeg3d-pytorch/train.py
```

The defaults are 100 epochs and a learning rate of `1e-4`. The output directory contains `training_log.csv` with per-epoch metrics, `best.pth` for the highest validation Dice, and `fseg.pth` for the final epoch.

Alternatively, select the data and a new output directory explicitly, then pass that run's checkpoint and log to the other scripts:

```bash
python train.py --data-root /path/to/data --run-dir runs/my-run --batch-size 1
python predict.py --checkpoint runs/my-run/best.pth --input /path/to/F3.npy --output runs/my-run/F3_fault.npy
python plot_metrics.py --log runs/my-run/training_log.csv --output runs/my-run/training_curves.png
python visualize.py --input /path/to/F3.npy --prediction runs/my-run/F3_fault.npy
```

`--batch-size` counts original volumes; each produces an original and flipped sample, so the model receives twice that many samples. An existing run directory is rejected to protect previous results. Training also accepts `--epochs` and `--learning-rate`. Input volumes must be finite and have positive standard deviation; labels must be finite values in `[0, 1]`. Invalid training files report their path.

## Training results

The [training log](check1/pytorch_baseline/training_log.csv) records the results of this PyTorch run. Epoch 100 had the highest validation Dice. The scores below are voxelwise metrics on the synthetic validation split at a probability threshold of `0.5`.

- Dice **0.8082**, IoU **0.6782**
- Precision **0.8166**, Recall **0.8000**

The [best checkpoint](check1/pytorch_baseline/best.pth) and the [final checkpoint](check1/pytorch_baseline/fseg.pth) correspond to the same epoch and contain identical model parameters.

![Training and validation curves over 100 epochs](results/curves/training_curves.png)

Run `python plot_metrics.py` from the repository root to regenerate the figure from the included CSV.

## F3 field-data example

1. Use the **F3 and Kerry3D** download link in FaultSSL's Quick start to obtain `F3.npy`. Place it **one directory above the repository root**. This example uses shape `(512, 384, 128)`; other nonempty 3D shapes are also accepted. [FaultSSL data download](https://github.com/douyimin/FaultSSL#quick-start)
2. From the repository root, run `python predict.py`. It loads the included `best.pth` and writes `results/F3/F3_fault.npy`.
3. Run `python visualize.py` and open the local browser views on ports `8080` and `8081`. The visualization hides fault probabilities below `0.5`. The saved volume retains the continuous probabilities.

The default inference uses `--patch-size 128 --overlap 32`, Gaussian blending, and CPU accumulation so GPU memory scales with the patch size. The entire input is standardized once, before splitting into windows. Each model input is zero-padded on its high sides to multiples of eight when necessary, then cropped back to its original shape. This preserves the existing behavior for inputs already divisible by eight and keeps the bundled weights compatible.

Window boundaries change the model's context, so sliding-window predictions are not identical to the original whole-volume results. The existing F3 figure was produced with the original whole-volume path. Use `python predict.py --whole-volume` to retain that path on a GPU with sufficient memory; it can require well over 16 GiB including intermediates and convolution workspaces. The model architecture, training loss, and included checkpoints have not been retrained for these fixes.

The viewer accepts `--ports 8080 8081`, `--position 12 9 102`, and `--threshold 0.5`. Default slice positions are clipped for smaller volumes. Run any script with `--help` for its path and configuration options.

## Regression tests

```bash
python -m pip install pytest
python -m pytest -q
```

The tests use generated data and small CPU models to check sample preservation, invalid inputs, padding/cropping, window coverage and blending, axis order, custom run paths, partial-batch loss weighting, and visualization setup. They do not measure full F3 accuracy or CUDA performance. CI also checks that the documented CIGVis extra exposes the browser backend.

The Netherlands offshore F3 seismic input comes from the test-data download shared by the FaultSSL team. Thanks to Yimin Dou, Kewen Li, Minghui Dong, and Yuan Xiao, the authors of FaultSSL, for making the test input available. The model in this repository generates the displayed predictions. [FaultSSL repository](https://github.com/douyimin/FaultSSL) · [FaultSSL paper](https://doi.org/10.1190/geo2023-0550.1)

![Three F3 seismic slices with the PyTorch model's fault probability overlay](results/F3/result1.png)

*F3 seismic amplitudes from the `F3.npy` file distributed by FaultSSL, shown in grayscale. The colored overlay shows fault probabilities predicted by this PyTorch model. The figure was rendered with CIGVis.* [FaultSSL dataset source](https://github.com/douyimin/FaultSSL#quick-start) · [CIGVis attribution](#cigvis-visualization)

## Attribution and licensing

- Xinming Wu released the original Keras code. The upstream README points to **CC BY-NC 4.0**. When redistributing adapted upstream material, retain the author credit and links to the original repository and license, identify the PyTorch adaptation, and observe the applicable noncommercial terms. The upstream README directs commercial licensing requests to the authors. [Upstream license statement](https://github.com/xinwucwp/faultSeg#license) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)
- The original FaultSeg3D authors provide the synthetic training and validation data. The FaultSSL authors provide the F3 download link. Obtain these datasets from their respective sources and follow the applicable data terms. [FaultSeg3D dataset](https://github.com/xinwucwp/faultSeg#dataset) · [FaultSSL data download](https://github.com/douyimin/FaultSSL#quick-start)

### CIGVis visualization

CIGVis is a third-party visualization library developed by the Computational Interpretation Group (CIG) at the University of Science and Technology of China and released under the MIT License. Credit for the library and its published method belongs to **Jintao Li, Yunzhi Shi, and Xinming Wu**. This project uses CIGVis in `visualize.py` to render the F3 seismic slices and overlay the model's predicted fault probabilities in linked browser views. [Original CIGVis project](https://github.com/JintaoLee-Roger/cigvis) · [MIT License](https://github.com/JintaoLee-Roger/cigvis/blob/main/LICENSE)

Jintao Li, Yunzhi Shi, and Xinming Wu (2025). *CIGVis: An open-source Python tool for the real-time interactive visualization of multidimensional geophysical data*. **Geophysics**, 90(1), F1–F10. [CIGVis paper DOI](https://doi.org/10.1190/geo2024-0041.1)

## Citation

Xinming Wu, Luming Liang, Yunzhi Shi, and Sergey Fomel (2019). *FaultSeg3D: Using synthetic data sets to train an end-to-end convolutional neural network for 3D seismic fault segmentation*. **Geophysics**, 84(3), IM35–IM45. [Paper DOI](https://doi.org/10.1190/geo2018-0646.1)

```bibtex
@article{wu2019faultseg3d,
  author  = {Wu, Xinming and Liang, Luming and Shi, Yunzhi and Fomel, Sergey},
  title   = {{FaultSeg3D}: Using synthetic data sets to train an end-to-end convolutional neural network for {3D} seismic fault segmentation},
  journal = {Geophysics},
  year    = {2019},
  volume  = {84},
  number  = {3},
  pages   = {IM35--IM45},
  doi     = {10.1190/geo2018-0646.1}
}
```
