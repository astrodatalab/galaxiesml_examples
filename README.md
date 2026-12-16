# GalaxiesML Examples

GalaxiesML is a dataset for use in machine learning in astronomy. This repository contains examples of how the GalaxiesML dataset can be used. 

The dataset is publicly available on **Zenodo** with the DOI: **[10.5281/zenodo.11117528](https://doi.org/10.5281/zenodo.11117528)**.

## Examples

- Redshift estimation - example of redshift estimation using photometry with a fully connected neural network and with images using a convolutional neural network (CNN).

### Custom HDF5 inputs, spectra and targets

Start by listing the dataset paths, shapes and dtypes in a split. This reads metadata only.

```python
from redshift_estimation.hdf5_fields import inspect_fields, JoinedField

catalog = "/path/to/training.hdf5"
for key, (shape, dtype) in inspect_fields(catalog).items():
    print(key, shape, dtype)
```

Both loaders have a `from_fields` helper. By default it pairs `image` with `specz_redshift` in file order and disables image scaling and class encoding. Choose any aligned numeric input and target. For example, the morphology files include `g_cmodel_mag` and `g_half_light_radius`. Use the HDF5 path of your actual flux array for spectra. The `specz_redshift` column contains one redshift per galaxy.

```python
from torch.utils.data import DataLoader
from redshift_estimation.pytorch.data_manage import HDF5ImageGenerator

dataset = HDF5ImageGenerator.from_fields(catalog, target_key="g_half_light_radius")
loader = DataLoader(dataset, batch_size=64, shuffle=True)
images, radii = next(iter(loader))
```

For **row-aligned spectra** in the same file, use a dataset path such as `input_key="spectra/flux"`. An array of shape `(N, wavelengths)` yields one flux vector per galaxy. Pass the same key as `target_key` to predict spectra from images. Use fixed-length spectra for ordinary batching.

For **spectra in another HDF5 file**, pass a `JoinedField` as the input or target. The primary catalog determines the sample order. Each primary ID must match exactly one external row. Extra external rows are allowed. Both ID columns must contain unique integers or strings. The loader reads the ID columns at setup and keeps a row map, then reads spectra by batch.

```python
from redshift_estimation.DataMakerPlus import HDF5DataGenerator

flux = JoinedField("/path/to/spectra.h5", "flux", id_key="object_id")
generator = HDF5DataGenerator.from_fields(
    catalog, input_key=flux, target_key="specz_redshift", batch_size=64,
)
spectra, redshifts = generator[0]
```

Both helpers accept the same `JoinedField`. Set `source_id_key` for the primary ID column and `id_key` for the external one. Both default to `object_id`. Call `close()` on the dataset or generator when finished.

The PyTorch `get_dataloaders(args)` helper also accepts `args.input_key` and `args.target_key` for both splits. Supply `train_path`, `validation_path` and `batch_size`. Image inputs with local scalar targets can use the CUDA pack. Spectral inputs, vector targets and external joins stream from HDF5. Choose a model that accepts your input shape and predicts your target shape. For non-redshift tasks, set `args.loss_fn` to a suitable PyTorch loss such as `torch.nn.L1Loss()` in the training helpers. This bypasses redshift clipping and uses the same loss for training and validation.

### PyTorch image loading

The PyTorch helpers are in `redshift_estimation/pytorch`. In a PyTorch environment with NumPy, h5py, scikit-learn, and tqdm, the example below reads a five-band training batch. Run it from a script in the repository root. The main guard allows Windows to start DataLoader workers.

```python
from types import SimpleNamespace
from redshift_estimation.pytorch.hdf5_training import get_dataloaders

if __name__ == "__main__":
    args = SimpleNamespace(
        dataset=1, image_size=64, data_fraction=1.0, batch_size=256, num_workers=4,
        train_path="E:/Datasets/5x64x64_training_with_morphology.hdf5",
        validation_path="E:/Datasets/5x64x64_validation_with_morphology.hdf5",
    )
    train_loader, val_loader = get_dataloaders(args)
    images, redshifts = next(iter(train_loader))
    print(images.shape, redshifts.shape)
```

`train_one_epoch` and `validate` accept these loaders and a PyTorch model with one output per galaxy. The higher-level `train` helper uses torchvision for its default ResNet18 and MLflow for tracking. The optional transfer-learning and LoRA paths depend on the original project's `transfer.py`.
 

### Tuning PyTorch input on Linux

Set the options on the argument object passed to `get_dataloaders` or `train`. On Linux, a CUDA training device selects automatic Bitshuffle + LZ4 packing for local five-band little-endian float32 images with scalar labels. Both GalaxiesML v6.1 resolutions, 64×64 and 127×127, are packed and decoded at their native size. The loader prepares training and validation images before the first update, then decodes each batch on the selected GPU. Labels come from the original file. Lossless packs can be shared across runs.

```python
args.device = "cuda"
args.train_path = "/mnt/raid/galaxies/5x64x64_training_with_morphology.hdf5"
args.validation_path = "/mnt/raid/galaxies/5x64x64_validation_with_morphology.hdf5"
```

**Prepare ahead of time.** Install `hdf5plugin` in the environment that builds the packs. The workstation or job that builds them can use a CPU. Run the following once per pair of source files on the training host. GPU decoding from a checkout uses the CUDA driver and NVRTC.

```bash
python -m pip install hdf5plugin
python -m redshift_estimation.pack_hdf5 \
    /mnt/raid/galaxies/5x64x64_training_with_morphology.hdf5 \
    /mnt/raid/galaxies/5x64x64_validation_with_morphology.hdf5
```

To prepare every v6.1 training, validation and testing split in a single directory, use Bash brace expansion. The command processes one file at a time and reuses completed packs.

```bash
data_dir=/path/to/GalaxiesML-v6.1
python -m redshift_estimation.pack_hdf5 \
    "$data_dir"/5x{64x64,127x127}_{training,validation,testing}_with_morphology.hdf5
```

For 127×127 training, set `args.image_size = 127` and point `args.train_path` and `args.validation_path` at the 127×127 originals. One decoded batch of 256 five-band images occupies 78.8 MiB, compared with 20 MiB at 64×64. Reduce the batch size if model activations exceed available GPU memory. Offline preparation stages up to 10 MiB of uncompressed pixels at a time at either resolution.

The packer writes image files under `.galaxiesml-packed` beside each source. Keep passing the **original paths** to the trainer so it can locate labels and match each pack to its source. For a different writable HDD directory, pass `--cache-dir /path/to/packs` to the preparation command and set `args.packed_cache_dir` to the same path during training. A full pack serves any subset. Without a full pack, a fractional training run packs only its selected rows. A changed source file gets a new cache identity. Reserve space for both the sources and the persistent packs.

Preparation also writes a small `.h5.idx` file beside each pack. The CUDA loader memory-maps this table to find compressed packets in sampler order. It uses 12 bytes per packed image plus a 72-byte header. Rerunning preparation or starting CUDA training adds the index to older packs from HDF5 metadata. Images are compressed only once. If an index is unavailable, the reader uses HDF5 chunk lookup. The loader prefetches one compressed batch and uses pinned host tensors for nonblocking transfers to CUDA.

On a Linux block device reported as rotational, the indexed loader reads the first four runs of a scattered batch serially. If those reads reach storage, up to eight workers read the remaining runs by file offset. Each worker holds at most 4 MiB of compressed data and copies packets into their original batch positions. Cached batches, dense reads and filesystems with unknown drive type use the serial path. This is automatic for both supported image sizes.

Packed CUDA training decodes one batch ahead by default. Training and validation reuse one CUDA stream across epochs. Set `args.packed_decode_overlap = False` to decode on the training stream and reduce GPU memory use. In Aurora's four-reader test, overlap cut warm training plus validation from 0.223 s to 0.209 s (6.3% less time) and used 38 MiB more reserved GPU memory. The original raw loader took 0.736 s on the same trace. Losses and model weights matched across 24 updates.

**Use raw input.** Set `args.hdf5_input = "raw"` to bypass packing and stream directly from HDF5. CPU and native Windows runs also use the ordinary loader. If CUDA decoding or writing the pack is unavailable during automatic setup, the trainer can fall back to source reads. The following worker and warm-up settings apply to that raw path. The packed loader reads ahead by one batch.

`prefetch_factor` is the number of batches queued **per worker**. At batch size 256, four workers with two batches each can queue about 160 MiB of 64×64 float32 images or 630 MiB at 127×127, plus labels and working buffers. In a container, check available shared memory with `df -h /dev/shm`. To select a process start method explicitly, set `args.multiprocessing_context = "forkserver"` inside the main guard. Omit both worker-only options when using `num_workers=0`.

On an HDD or RAID mount, compare worker counts 0, 1, 2, and 4 using the same shuffled examples. Record first-batch latency, first-pass and repeat-pass samples/sec, and elapsed training time. A repeat pass can hit the OS or array's SSD cache. On warm WSL2 ext4 storage, the CPU loader processed 27,433 images/s with zero workers and 37,393 with four workers and two prefetched batches per worker. The first batch took 25 ms and 136 ms respectively. Four workers with prefetch depth two is already the PyTorch example's default. A cold HDD can favor fewer workers when concurrent reads increase seeks.

### Reading HDF5 images on an HDD

The Keras CNN shuffles batches of consecutive images. Its loader reads each consecutive batch in one slice, reuses the HDF5 handle within a worker and caches up to 64 MiB of small label and photometry columns per generator. At batch size 256, five float32 bands at 64×64 occupy 20 MiB per batch.

The PyTorch example shuffles individual galaxies. It combines adjacent row reads and returns samples in the sampler's order. For a short shuffled run on one HDD, try `args.num_workers = 0` and `args.hdd_window_batches = 8`. The first batch is read immediately. Subsequent batches within the window are read in file order. Larger windows can increase the wait for the second batch. `args.hdd_window_mib` defaults to 160 MiB of image payload, with a minimum of one batch. Labels, collation, pinning and temporary buffers use additional memory. Custom transforms use a one-batch window to preserve random augmentation order.

For repeated access to a dataset or subset, enable the optional OS page-cache warm-up with `args.warm_hdd_cache = True` in PyTorch or `--warm-hdd-cache` in Keras. Set `args.hdd_cache_budget_mib` or `--hdd-cache-budget-mib` to cap the estimated image footprint. The default budget uses half the available RAM and accounts for visible Linux cgroup v2 limits. A zero budget skips a nonempty scan. If the images exceed the budget, training streams batches immediately. Linux can reclaim pages between runs. The budget excludes kernel read-ahead and model memory.

Run the loader check from a checkout using the framework environment you train in. Add `--warm-cache --warm-fraction 0.01 --hdd-cache-budget-mib 256` to exercise subset warm-up.

```bash
python -m redshift_estimation.benchmark_hdd --file /path/to/training.hdf5
```

### Full training runs

**PyTorch ResNet18.** Use a Linux CUDA environment with PyTorch, torchvision, h5py, NumPy, scikit-learn, tqdm, MLflow and hdf5plugin. The SQLite tracking example was tested with MLflow 2.22.2 and SQLAlchemy 2.0.43. Set the paths to the original split files and choose their native size (64 or 127).

```bash
export IMAGE_SIZE=64
export TRAIN_H5=/path/to/5x64x64_training_with_morphology.hdf5
export VAL_H5=/path/to/5x64x64_validation_with_morphology.hdf5
```

Save this as `train_full.py` in the repository root and run `python train_full.py`. It trains on all training rows and validates on the full validation split after each epoch. The first run prepares any missing packs.

```python
import os
from types import SimpleNamespace

from redshift_estimation.pytorch.hdf5_training import train

if __name__ == "__main__":
    args = SimpleNamespace(
        train_path=os.environ["TRAIN_H5"], validation_path=os.environ["VAL_H5"],
        dataset=1, image_size=int(os.environ["IMAGE_SIZE"]), data_fraction=1.0, device="cuda",
        epochs=int(os.environ.get("EPOCHS", "200")), batch_size=256, lr=1e-4,
        scheduler=False, early_stopping=False, save_frequency=10, checkpoint=None,
        run_name="galaxies-resnet18", model_description="Five-band ResNet18",
        nested=False, transfer_learn=False, lora_flag=False,
        activation="relu", dropout_rate=0.0, hidden_dims=[],
    )
    tracking = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///galaxies-runs.db")
    best = train(args, mlflow_uri=tracking)
    print(f"Best smoothed validation loss: {best:.6f}")
```

**Keras CNN.** In the repository's TensorFlow environment, point the existing trainer at the directory containing the original training, validation and testing splits.

```bash
python redshift_estimation/train_cnn_v3.py --data-dir /path/to/split-files --image_size 64 --epochs 200
```

### Reproducing the training comparisons

#### Comparing a packed file with physical shards

Run the standalone probe on Linux or Windows with Python 3.10+, h5py and NumPy. Pass an existing **full image pack** printed by the preparation command. The probe creates one flat copy of the compressed packets and eight physical shard files from the same 16,384 rows, then removes the copies. The default run needs about 2.7 GiB of available same-volume scratch for 64×64 images. For 127×127, start with `--rows 4096 --shard-rows 512` for a similar scratch requirement.

```bash
python3 -u tools/benchmark_packed_shards.py /path/to/prepared-full.h5
```

The probe reports packet reads, assembly and hashing for alternative layouts. The training comparisons below use the original application loaders as their baselines.

#### End-to-end training

On Linux, run the following commands from the repository root with the source HDD idle. `--evict-subset` requests eviction of the selected image pages. Check the starting residency reported for each trial. An immediate replay can read entirely from the OS page cache.

**Keras CNN.** This comparison requires a TensorFlow GPU environment supporting Keras 2 and channels-first convolution. It reads eight fixed training batches and one held-out batch from the 64×64 file, repeating both passes with each loader. The benchmark compares normalized images, five magnitudes, labels, training and validation metrics, and model weights after eight and sixteen Adam updates.

```bash
baseline=$(mktemp)
git show c3b633bd8826d19a171a3b1435b41e5c646e80a9:redshift_estimation/DataMakerPlus.py > "$baseline"
python -m redshift_estimation.benchmark_keras_hdd --file /path/to/training.hdf5 \
    --baseline-loader "$baseline" --evict-subset
```

**PyTorch ResNet18.** The benchmark runs the starting four-worker loader and the PR's packed CUDA loader on the same filesystem. Use the full-pack invocation below to reproduce the before-and-after timings.

Build the archive with Python, a Linux x86-64 hdf5plugin wheel compatible with the training environment, the CUDA NVRTC library, and the torchvision source directory and license. Set `ORIGINAL_PYTORCH_DIR` to the directory containing the original `data_manage.py`, `hdf5_training.py` and `utils.py`. The tested codec wheel was hdf5plugin 5.1.0.

```bash
python tools/build_hdd_training_probe.py --output galaxies_hdd_train.pyz \
    --wheel "$HDF5PLUGIN_WHEEL" --nvrtc "$NVRTC_LIBRARY" --original-dir "$ORIGINAL_PYTORCH_DIR" \
    --torchvision-root "$TORCHVISION_ROOT" --torchvision-license "$TORCHVISION_LICENSE"
```

Use `--scratch-dir` for a writable directory on the source filesystem. Compare `source-original` and `packed-adaptive` for the baseline and the current default, which combines adaptive HDD reads with CUDA decode overlap.

```bash
python3 -u galaxies_hdd_train.pyz --file /path/to/training.hdf5 --evict-subset --compare-reads --full-pack
```

Both rounds train and validate on the same rows, reversing the order of the three loaders. The report shows preparation time, cold and replay train-plus-validation times, and throughput. For the adaptive loader, `cold_dispatches` counts batches that used concurrent reads. Use `--compare-index` to isolate HDF5 chunk lookup versus the mapped index with serial reads. Full packs persist on the source filesystem. Use `--cache-dir` for an existing pack location, or omit `--full-pack` for a temporary compact pack.

Check the selected-page residency before interpreting cold timings. On private benchmark copies, add `--evict-whole-file` if range eviction leaves image pages resident. This also requests eviction of unrelated pages in that input file from the OS cache.

For a 127×127 file, start the probe with `--batch-size 64` to fit the default 384 MiB loader budget. The probe calculates its page ranges, disk and memory estimates from the input dimensions.

#### Results against the original loaders

The Keras baseline is the original HDF5 generator from upstream `main` at `c3b633b`. The PyTorch ResNet18 example was supplied separately. Its baseline is the original four-worker raw HDF5 loader and training functions from that upload. Each comparison uses the same model, rows, batch order and update count within its framework. [Upstream redshift examples](https://github.com/astrodatalab/galaxiesml_examples/tree/c3b633bd8826d19a171a3b1435b41e5c646e80a9/redshift_estimation)

**Training plus validation, before and after.** Each pass used 2,048 training images and 256 held-out images at 64×64. Aurora sampled from the 204,573-image source. The local test sampled from a private 32,768-image copy on the G: HDD. PyTorch used a prepared pack for the optimized runs. Keras read ordinary HDF5 in both cases.

| System and configuration | Cold baseline → optimized | Cold time saved | Cached baseline → optimized | Cached time saved |
| --- | ---: | ---: | ---: | ---: |
| Local G: HDD + RTX 3090, PyTorch default (eight reads and overlap) | 15.754 → 8.865 s | 43.7% | 0.783 → 0.273 s | 65.1% |
| Aurora Seagate HDD + RTX A6000, PyTorch eight reads, overlap off | 11.454 → 6.427 s | 43.9% | 0.777 → 0.226 s | 70.9% |
| Aurora, PyTorch four reads, overlap on | 11.095 → 7.487 s | 32.5% | 0.736 → 0.209 s | 71.6% |
| Aurora, Keras CNN, deterministic graph | 3.930 → 3.875 s | 1.4% | 0.515 → 0.449 s | 12.8% |

On the local HDD, the combined default increased training throughput from 156 to 260 images/s cold (+66.7%) and 3,992 to 8,187 images/s warm (+105.1%). Mean time per optimizer update fell from 1,641 to 984 ms cold and from 64.3 to 31.3 ms warm. The two rounds ran in opposite order under WSL2 with PyTorch 2.5.1. Both rounds matched the original batches, losses, update counts and final weights. Windows physical-disk counters recorded 171.5 MiB read per optimized cold pass and zero on replay.

**Aurora PyTorch training metrics from the eight-reader trial.** One step updates 256 images. Rates and step times include waiting for input and exclude validation.

| Metric | Original four-worker loader | Current adaptive indexed loader |
| --- | ---: | ---: |
| First cold update | 4.776 s | **0.759 s** |
| Cold training images/s | 222 | **359** |
| Warm training images/s | 4,080 | **9,832** |
| Cold ms/update | 1,155.4 | **713.3** |
| Warm ms/update | 63.2 | **26.0** |

Aurora ran PyTorch 2.3.1 with eager ResNet18. The eight-reader trial reports medians of two rounds in opposite order, each starting with zero selected image pages resident and followed by a cached replay. The overlap trial used four readers and reports the first epoch and the median of the next two. Keras used its deterministic TensorFlow 2.11 graph. Its cold timing includes first-fit overhead and its warm figure is the median of the next two passes.

Cold reads on Aurora fell from 201.6 to 187.4 MiB for Keras and from 188.9 to 166.0 MiB for PyTorch. The PyTorch times exclude the one-time full pack and index build, which previously took 190.54 s for the 64×64 training split. Reopening them took 0.004 s. Each framework matched its baseline's losses and final weights in these tests. Full shuffled epoch timing remains unmeasured.

### PyTorch CUDA training options

The image trainer uses eager PyTorch by default. The following settings are available for FP32 experiments on Linux.

| Configuration on the argument object passed to `train` | What it changes |
| --- | --- |
| `args.compile_model = True` | Compiles the model in place with PyTorch's default compiler. The first pass pays compilation overhead. Validation or a different batch shape can trigger another compilation. |
| `args.channels_last = True`, `args.fused_adam = True`, `args.cudnn_benchmark = True` | Uses channels-last memory for images and convolution weights, PyTorch's fused Adam optimizer, and cuDNN algorithm selection. Input tensors still have logical shape `(N, 5, H, W)`. Each setting is independently selectable. |

All four options default to `False`. With a prepared pack on Aurora, PyTorch compilation took 25.162 s for the first training and validation pass, including first-use compilation, and 0.218 s on warm replay. The matched eager run took 7.509 s and 0.212 s. Compiled losses and model state exceeded the benchmark tolerances across all three epochs. [PyTorch memory formats](https://docs.pytorch.org/tutorials/intermediate/memory_format_tutorial.html)

# Examples
- Redshift estimation - example of redshift estimation using photometry with a fully connected neural network and with images using a convolutional neural network (CNN)

# Table of Contents
- [Examples](#examples)
- [Setup Instructions](#setup-instructions)
  - [System Requirements](#system-requirements)
    - [Hardware Requirements](#hardware-requirements)
      - [Training Configuration](#training-configuration)
      - [Evaluation/Inference Configuration](#evaluationinference-configuration)
  - [Prerequisites](#prerequisites)
  - [Installation Steps](#installation-steps)
    - [Windows Installation](#windows-installation)
      1. [Clone the Github Repository](#1-clone-the-github-repository)
      2. [Install Miniconda](#2-install-miniconda)
      3. [Miniconda Environment Creation](#3-miniconda-environment-creation)
      4. [Miniconda Environment Activation/GPU Installation](#4-miniconda-environment-activationgpu-installation)
      5. [Install Dependencies](#5-install-dependencies)
      6. [Configure Training File](#6-configure-training-file)
      7. [Run the Training Script](#7-run-the-training-script)
    - [Linux Installation](#linux-installation)
      1. [Check Prerequisites](#check-prerequisites)
         - [Open Terminal](#open-terminal)
         - [Install Git](#install-git)
         - [Check/Install GPU Drivers](#checkinstall-gpu-drivers)
      2. [Install Miniconda](#install-miniconda)
      3. [Create and Activate Conda Environment](#create-and-activate-conda-environment)
      4. [Install CUDA and cuDNN](#install-cuda-and-cudnn)
      5. [Clone the Repository](#clone-the-repository)
      6. [Install Requirements](#install-requirements)
      7. [Configure and Run Training](#configure-and-run-training)
        - [Training Parameters](#training-parameters)
## Setup Instructions
> **Disclaimer**: These instructions are designed for Windows and Linux, this code is incompatible with MAC.

### **System Requirements**:

## Hardware Requirements

### System Requirements
```
| Component | Requirement                                     |
|-----------|------------------------------------------------|
| OS        | Windows 10/11 64-bit or Linux (Ubuntu 20.04+)                           |
```

### Training Configuration

#### Minimum Specifications
```
| Component | Requirement                                     |
|-----------|------------------------------------------------|
| GPU       | NVIDIA GPU with 8GB VRAM (GTX 1070 or better)  |
| CPU       | Quad-core processor (Intel i5/AMD Ryzen 5)     |
| RAM       | 8GB DDR4 (16GB recommended)                    |
```

#### Recommended Specifications
```
| Component | Requirement                                     |
|-----------|------------------------------------------------|
| GPU       | NVIDIA GPU with 12GB+ VRAM (RTX 3060 Ti+)      |
| CPU       | 6+ core processor (Intel i7/AMD Ryzen 7)       |
| RAM       | 16GB DDR4                                      |
```

### Evaluation/Inference Configuration
```
| Component | Requirement                                     |
|-----------|------------------------------------------------|
| GPU       | NVIDIA GPU with 6GB+ VRAM                      |
| CPU       | Quad-core processor (Intel i5/AMD Ryzen 5)     |
| RAM       | 8GB DDR4                                       |
```

> **Note**: The application uses GPU memory management and data generators to optimize resource utilization. Performance may vary based on specific hardware configurations and concurrent system load. 

# **Prologue**: *Setting Everything Up*

You will need do download the datasets from the link above (5x127x127 or 5x64x64):

- 5x64x64_training_with_morphology.hdf5
- 5x64x64_validation_with_morphology.hdf5
- 5x64x64_testing_with_morphology.hdf5

## **Prerequisites**:

- Visual Studio Code installed
- GIT installed
- MiniConda Installed (Miniconda3-py310_24.9.2-0)

# 0. **Install GIT**

   You will need to install GIT. You can install it using Windows Package Manager from within any terminal (CMD, Git Bash, Powershell, etc):

 ```
 winget install Git.Git
 ```
Afterward check if it has been successfully installed using the command 
```
git --version
```


 

# 1. **Clone the Github repository**

Clone the Github Repository into Visual Studio Code:

1. Copy the HTTPS link from the GitHub

   ![HTTPS](setup_images/image-3.png)

2. Launch Visual Studio Code and select "Clone Git Repository"

   ![Clone](setup_images/image-5.png)

3. Paste the HTTPS link into the bar and press enter 

   ![Paste](setup_images/image-7.png)

4. Select a directory for the cloned repo to go in 

5. Select "open" when this prompt appears

   ![Window](setup_images/image-9.png)

6. Select "Yes, I trust the authors" 

   ![Trust](setup_images/image-10.png)

# 2. **Install Miniconda**

Miniconda is a lightweight distribution of Conda, a package manager, and environment manager designed for Python and other programming languages. You will need to install Miniconda for Python 3.10.

1. Visit the download archive: https://repo.anaconda.com/miniconda/
2. Find the installer: "Miniconda3-py310_24.9.2-0-Windows-x86_64.exe	83.3M	2024-10-23 02:24:15" 
   - You can use CTRL+F to search for this exact filename
3. Download and run the installer
   - Leave everything unchecked except for "create shortcuts"
   - Optional: Select "Add Miniconda to my PATH Environment Variable" for convenience (however this may create conflicts with other Python versions)
   - Optional: Select "Clear the package cache upon completion" if low on disk space

![MiniCondaInstallation](setup_images/image-6.png)

# 3. **Miniconda Environment Creation**

1. Open a new CMD terminal in VS Code:

   ![Terminal](setup_images/image-11.png)

2. If it shows "powershell" instead of "cmd":

   ![powershell](setup_images/image-12.png)

3. Create a new cmd terminal:

   ![CMD](setup_images/image-13.png)

4. Ensure "cmd" is selected:

   ![SelectTerminal](setup_images/image-14.png)

Your terminal should look like this:

![CMDTerminal](setup_images/image-15.png)

Not like this (Powershell):

![PowershellTerminal](setup_images/image-16.png)

5. Create the environment by typing:
   ```
   C:\Users\YourUsername\miniconda3\Scripts\conda.exe create -n tf210 python=3.10
   ```
   - Replace "YourUsername" with your actual username
   - Adjust path if Miniconda is installed elsewhere

6. Type "y" when prompted:

   ![SelectYes](setup_images/image-8.png)

# 4. **Miniconda Environment Activation/CUDA Installation**

1. Open Command Palette (CTRL + SHIFT + P)
2. Type "Python: Select Interpreter" and select Python 3.10.16 (tf210)

   ![Interpreter](setup_images/image-17.png)

3. Open a new CMD terminal - you should see (tf210) in the path:

   ![tf210](setup_images/image-18.png)

4. If (tf210) is not visible, manually activate:
   ```
   conda activate tf210
   ```
   or
   ```
   C:\Users\YourUsername\miniconda3\Scripts\conda.exe activate tf210
   ```

5. Install CUDA and cuDNN:
   ```
   conda install -c conda-forge cudatoolkit=11.2 cudnn=8.1
   ```

6. Type "y" when prompted:

   ![Yes](setup_images/image-19.png)

# 5. **Install Dependencies**

1. Install requirements:
   ```
   pip install -r requirementsW.txt
   ```

2. Verify CUDA installation:
   ```
   python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
   ```

   Successful output should look like:

   ![GPUs](setup_images/image-20.png)

   *Note: An empty list ([]) indicates TensorFlow is not detecting the GPU.*

# 6. **Configure Training File**

Place the training, validation, and testing HDF5 splits in one directory. The script defaults to `E:/Datasets`. Use `--data-dir` to select a different directory.

# 7. **Run the Training Script**

1. Navigate to the correct directory:
   ```
   cd redshift_estimation
   ```

2. Start training:
   ```
   python train_cnn_v3.py --data-dir "E:/Datasets" --image_size 64 --epochs 200 --batch_size 256 --learning_rate 0.0001
   ```

### Training Parameters:
- **--image_size**: Set to 64 or 127 depending on the dataset you downloaded
- **--epochs**: Number of training epochs (default: 200)
- **--batch_size**: Number of samples per training batch (default: 256)
- **--learning_rate**: Learning rate for training (default: 0.0001)

Training progress will be displayed in the terminal, including loss values and other metrics. Checkpoints will be saved automatically during training. If using TensorBoard, logs will be available in /data2/logs/. Once training is complete, the trained model weights will be stored in /data2/models/.



# Linux instructions:

## Check Prerequisites:

## Open Terminal
* Press Ctrl + Alt + T to open a terminal window

* Or find "Terminal" in your system's application menu

## Install Git
First, we'll install Git:

```
sudo apt update
```

```
sudo apt install git
```

```
git --version  
```
(verify it has installed successfully)

## Check/install GPU drivers

*	Next, check if you have the required NVIDIA drivers installed:

```
nvidia-smi
```

You should see something like this:

![GPUInfo](setup_images/Linux5.PNG)

This shows your GPU information. If you see this and you see a driver verion greater than 450.80.02, you can skip the following steps. 

* If you don’t see something similar to the above image you’ll need to install NVIDIA drivers: 

```
sudo apt update
```
```
sudo apt install nvidia-driver-535
```
**Note:** Depending on your GPU model and Linux distribution, you might need a different driver version. You can check available versions with:
```
ubuntu-drivers devices
```
**Note:** For compatibility with CUDA 11.2 and TensorFlow 2.10, you need a NVIDIA driver version at least greater than 450.80.02.  


## Installing Miniconda:

* Create/navigate to a directory for your miniconda installation
*Example:*

```
mkdir ~/Downloads
```
```
cd ~/Downloads
```
* Install Miniconda:

```
wget https://repo.anaconda.com/miniconda/Miniconda3-py310_24.9.2-0-Linux-x86_64.sh

```
```
chmod +x Miniconda3-py310_24.9.2-0-Linux-x86_64.sh
```
```
./Miniconda3-py310_24.9.2-0-Linux-x86_64.sh
```
* Press enter when prompted (hold enter key to scroll through terms and conditions)

![Miniconda](setup_images/Linux1.PNG)
 

* When you get to the end type “yes” and press enter when prompted

![Miniconda2](setup_images/Linux2.PNG)

It will say something like: 

"Confirm the installation location: 

Miniconda3 will now be installed into this location:
/home/your_username/miniconda3

  - Press ENTER to confirm the location
  - Press CTRL-C to abort the installation
  - Or specify a different location below

"

* As the message indicates, you can choose to paste a separate path or press enter to confirm the current default installation location. 

* When prompted, type “no” into the terminal. 
 
 
![Miniconda3](setup_images/Linux3.PNG)

* It should now say “Thank you for installing Miniconda3!” 
 
* Verify Miniconda has been successfully installed by typing the command:
```
/home/your_username/miniconda3/bin/conda –-version
```
*(make sure to replace with your specific path)*

* You should see a version number like “conda 24.9.2” which indicates Miniconda has been successfully installed

# Conda Environment Creation/Activation

* Now we need to create a new conda environment using Python 3.10

Type 
```
/home/your_username/miniconda3/bin/conda create -n galaxies python=3.10

```
*(replace with your path)*

Type “y” and then enter when prompted

* Next we need to activate the environment. 

Type:

```
source /home/your_username/miniconda3/bin/activate galaxies
```
*(replace with your actual path to your miniconda3 folder)*

and press enter

* You should now see “galaxies” in front of your terminal, indicating the environment has been successfully activated 

*Example:*

![GalaxiesEnv](setup_images/Linux4.PNG)

## Installing CUDA and cuDNN

* Next we need to install the compatible CUDA and cudNN versions for this project

Type:
```
/home/your_username/miniconda3/bin/conda install -c conda-forge cudatoolkit=11.2 cudnn=8.1
```
* Type "y" when prompted and press enter


* CUDA and cuDNN should now successfully be installed, to confirm type:
``` 
nvcc --version
```
which should return a CUDA version.

## Cloning the Repository
* Now we need to clone the GitHub repo

* If you are in the miniconda3 folder, navigate out of it to an appropriate folder to clone the repo, for example: 
```
cd /home/your_username/downloads
```

* Next, type git clone (HTTPS link to repo) for example: 
```
git clone https://github.com/astrodatalab/galaxiesml_examples.git
```
* Then navigate into the directory

```
cd galaxiesml_examples
```

## Installing Requirements
**NOTE:** *Very important!* 

For the below step, make sure to type "requirementsL.txt" NOT "requirementsW.txt".

The "W" stands for Windows while the "L" stands for Linux, and they have different package versions. If you attempt to install the Windows requirementsW.txt you will run into errors.

* Type 
 
```
/shared/jacob_software/miniconda3/bin/pip install -r requirementsL.txt
```

* Now verify that Tensorflow is working correctly
```
 python -c "import tensorflow as tf; print(tf.__version__)"
 ```
* This should return "2.10.0"

* Next we need to verify that CUDA is properly configured 

Type: 

``` 
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```
It should return a message that looks something like this: 

![GPUTF](setup_images/Linux6.PNG)

If you just have empty brackets "[ ]" it indicated Cuda has not been successfully installed/configured

## Training the CNN
 
From the repository root, point the Keras training script at the directory containing all three HDF5 splits.

```bash
python redshift_estimation/train_cnn_v3.py --data-dir /mnt/raid/galaxies --image_size 64
```

Choose `--image_size 64` or `127` to match the files. The defaults are 200 epochs, batch size 256, learning rate 0.0001, and one loader thread. To try a threaded Keras queue, add `--workers 2 --max-queue-size 2`. Queue size is measured in batches and applies when the worker pool is active. Compare elapsed training time with the one-worker default on the same mount. The script writes checkpoints under `/data2/models/` and TensorBoard logs under `/data2/logs/`.
