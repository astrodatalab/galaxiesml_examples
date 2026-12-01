# GalaxiesML Examples

GalaxiesML is a dataset for use in machine learning in astronomy. This repository contains examples of how the GalaxiesML dataset can be used. 

The dataset is publicly available on **Zenodo** with the DOI: **[10.5281/zenodo.11117528](https://doi.org/10.5281/zenodo.11117528)**.

## Examples

- Redshift estimation - example of redshift estimation using photometry with a fully connected neural network and with images using a convolutional neural network (CNN).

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

On a Linux block device reported as rotational, the indexed loader reads the first four runs of a scattered batch serially. If the reader thread incurred filesystem input, up to four workers read the remaining runs by file offset. Each worker holds at most 4 MiB of compressed data and copies packets into their original batch positions. Cached batches, dense reads and filesystems with unknown drive type use the serial path. This is automatic for both supported image sizes.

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

### Reproducing the training comparisons

#### Comparing a packed file with physical shards

Run the standalone probe on Linux or Windows with Python 3.10+, h5py and NumPy. Pass an existing **full image pack** printed by the preparation command. The probe creates one flat copy of the compressed packets and eight physical shard files from the same 16,384 rows, then removes the copies. The default run needs about 2.7 GiB of available same-volume scratch for 64×64 images. For 127×127, start with `--rows 4096 --shard-rows 512` for a similar scratch requirement.

```bash
python3 -u tools/benchmark_packed_shards.py /path/to/prepared-full.h5
```

On the **local Windows desktop G: SATA HDD** (WD20EZRZ, h5py 3.11, HDF5 1.12.1), the probe timed delivery and hashing of the compressed packets for 768 shuffled 64×64 images in batches of 64. Each of two seeds used the same rows for every layout. Direct trials bypassed the Windows file cache and followed a 384 MiB read of unrelated data. Drive caches can still contribute. The replay followed a buffered priming pass. These are input timings. The ResNet18 and Keras measurements below include training.

| Packet layout | Batches per window | Median direct | Median replay |
| --- | ---: | ---: | ---: |
| Existing HDF5 pack, HDF5 chunk lookup | 1 | 6.404 s | 0.476 s |
| Same HDF5 pack, mapped offset index | 1 | 6.016 s | 0.056 s |
| Same HDF5 pack, mapped offset index | 4 | 5.810 s | 0.055 s |
| One flat packet file, mapped index | 4 | 5.485 s | 0.055 s |
| Eight physical shards, mapped index | 4 | 5.524 s | 0.055 s |

Window size four staged at most **17.6 MiB** of packets from the **1,125.4 MiB** working set. On the existing indexed pack, median worst later-batch wait grew from **0.616 s to 1.982 s**. Every batch matched the source packet bytes in sampler order. The production loader uses the mapped index and one-batch read-ahead.

On the **local RTX 3090 under WSL2**, using the existing full 64×64 packs on the Windows-mounted **G: HDD**, adding the training index took **1.42 s** for 204,573 images (2.34 MiB). Adding the validation index took **0.19 s** for 40,914 images. In a primed ResNet18 comparison, each pass trained on 256 images and validated on 51 at batch size 64. Median train-plus-validation time over two runs per mode was **6.974 s** with per-row HDF5 chunk lookup and **0.258 s** with the mapped index (h5py 3.16, HDF5 2.0). Losses and final model weights matched. These figures reflect metadata access across the WSL2 Windows mount. Aurora's native ext4 filesystem has different lookup costs.

#### End-to-end training

On Linux, run the following commands from the repository root with the source HDD idle. `--evict-subset` requests eviction of the selected image pages. Check the starting residency reported for each trial. An immediate replay can read entirely from the OS page cache.

**Keras CNN.** This comparison requires a TensorFlow GPU environment supporting Keras 2 and channels-first convolution. It reads eight fixed training batches and one held-out batch from the 64×64 file, repeating both passes with each loader. The benchmark compares normalized images, five magnitudes, labels, training and validation metrics, and model weights after eight and sixteen Adam updates.

```bash
baseline=$(mktemp)
git show c3b633bd8826d19a171a3b1435b41e5c646e80a9:redshift_estimation/DataMakerPlus.py > "$baseline"
python -m redshift_estimation.benchmark_keras_hdd --file /path/to/training.hdf5 \
    --baseline-loader "$baseline" --evict-subset
```

In a matched run on a single SATA HDD with an RTX A6000, TensorFlow 2.11 and batch size 256, the first training and validation pass took **4.931 s → 3.981 s** and storage reads fell **418.3 → 189.9 MiB**. The replay took **0.556 s → 0.493 s**, with zero storage reads in both cases. All compared values matched. The timings include Keras first-fit overhead.

**PyTorch ResNet18.** The benchmark compares the ordinary HDF5 source with a private packed copy of the same subset on the same filesystem. It supports raw chunks, lossless Bitshuffle + LZ4, CPU or CUDA decoding, and a one-batch prefetch queue. Packing and training times are reported separately. The benchmark discards its private pack at exit. The regular CUDA trainer uses the persistent packs described above.

Build the archive with Python, a Linux x86-64 hdf5plugin wheel compatible with the training environment, the CUDA NVRTC library, and the torchvision source directory and license. For example, set the four uppercase shell variables below to their respective paths. The tested codec wheel was hdf5plugin 5.1.0.

```bash
python tools/build_hdd_training_probe.py --output galaxies_hdd_train.pyz \
    --wheel "$HDF5PLUGIN_WHEEL" --nvrtc "$NVRTC_LIBRARY" \
    --torchvision-root "$TORCHVISION_ROOT" --torchvision-license "$TORCHVISION_LICENSE"
python -u galaxies_hdd_train.pyz --file /path/to/training.hdf5 --evict-subset
```

Use `--scratch-dir` for a writable directory on the source filesystem. To compare with a separate copy of the starting PyTorch implementation, pass `--original-dir` to the builder with the directory containing its `data_manage.py`, `hdf5_training.py` and `utils.py`, then pass `--compare-original` to the archive.

To compare the original raw loader, serial indexed reads and the adaptive indexed loader, build the archive with `--original-dir` and run:

```bash
python3 -u galaxies_hdd_train.pyz --evict-subset --compare-reads --full-pack
```

Both rounds train and validate on the same rows, reversing the order of the three loaders. The report shows preparation time, cold and replay train-plus-validation times, and throughput. For the adaptive loader, `cold_dispatches` counts batches that used concurrent reads. Use `--compare-index` to isolate HDF5 chunk lookup versus the mapped index with serial reads. Full packs persist on the source filesystem. Use `--cache-dir` for an existing pack location, or omit `--full-pack` for a temporary compact pack.

Check the selected-page residency before interpreting cold timings. On private benchmark copies, add `--evict-whole-file` if range eviction leaves image pages resident. This also requests eviction of unrelated pages in that input file from the OS cache.

For a 127×127 file, start the probe with `--batch-size 64` to fit the default 384 MiB loader budget. The probe calculates its page ranges, disk and memory estimates from the input dimensions.

**Local G: HDD and RTX 3090, adaptive indexed reads.** This ResNet18 comparison used the full 204,573-row 64×64 pack, eight shuffled training batches and one validation batch (256 images each). The source and pack were on an ext4 virtual disk backed by the local WD20EZRZ HDD. The software was Ubuntu WSL2, PyTorch 2.5.1, CUDA 12.1, h5py 3.16 and HDF5 2.0. Cold times are medians from two rounds run in opposite order, excluding one-time pack creation.

| Loader | Cold train + validation | First cold update | Cold training input wait |
| --- | ---: | ---: | ---: |
| Original four-worker raw HDF5 | 17.463 s | 7.197 s | 13.699 s |
| Indexed LZ4, serial reads | 19.415 s | 2.276 s | 15.959 s |
| Indexed LZ4, adaptive reads | **12.361 s** | **1.565 s** | **9.352 s** |

Adaptive reads cut cold wall time **29.2% versus raw** and **36.3% versus serial indexed reads**. Every cold trial started with zero selected pages resident. Windows physical-disk counters recorded approximately 195.5 MiB from G: for raw and 166.8 MiB for either packed path, with zero on replay. The adaptive loader dispatched concurrent reads for all nine cold batches and zero replay batches in each round. Batches, losses, update counts and final weights matched.

In a separate warm check, each loader replayed the selected batches eight times on the same local desktop. Median training plus validation took **1.888 s** with the original four-worker raw loader, **0.882 s** with the indexed loader from commit `0d36062`, and **0.746 s** with adaptive reads. Median input wait across the eight training steps was **78.5 ms** for the previous indexed loader and **77.7 ms** for adaptive reads. Both packed paths read zero bytes from storage on replay. Desktop GPU timings varied across passes.

**Aurora PyTorch ResNet18, adaptive reads from the full 64×64 pack.** Aurora reused its 204,573-image pack and index in 0.004 s. The source and pack were on the single Seagate HDD mounted at `/data` (ext4). The RTX A6000 ran PyTorch 2.3.1 with CUDA 12.1, h5py 3.11.0 and HDF5 1.14.2. Each pass used the same eight shuffled batches of 256 training images and one held-out batch. These are medians from two rounds in opposite order. Totals include validation. Training rates include input wait.

| Loader | Cold total | Cached replay | First cold update | Train images/s, cold / replay | ms/update, cold / replay |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original four-worker raw HDF5 | 11.684 s | 0.809 s | 4.774 s | 217 / 3,962 | 1,181.6 / 64.6 |
| Indexed LZ4, serial reads | 13.600 s | **0.223 s** | 1.517 s | 169 / 10,007 | 1,517.2 / 25.6 |
| Indexed LZ4, adaptive reads | **7.554 s** | 0.228 s | **0.860 s** | 304 / 9,790 | 842.2 / 26.1 |

Adaptive reads saved **4.130 s (35.3%) cold versus raw** and **6.046 s (44.5%) versus serial indexed reads**. Both indexed paths read 166.0 MiB cold. Adaptive scheduling reduced cold training input wait from 11.975 to 6.569 s. On replay, adaptive reads were **3.55× faster than raw** and took **5 ms longer than serial indexed reads** (2.3%). All nine batches used concurrent reads cold, and zero used them on replay, in both rounds. Cache residency was verified for the selected pages. All replays recorded zero storage reads, all paths reserved 924 MiB of GPU memory, and batches, losses, update counts and final weights matched. These timings cover the sampled batches from the full pack.

**Aurora PyTorch ResNet18, sparse batches from a full 64×64 pack, serial packed reads.** On Aurora's single Seagate SATA HDD (`/data`, ext4) and RTX A6000, the benchmark packed all 204,573 images in the 64×64 training file. Preparation took **190.540 s** including index setup. The persistent pack occupied **13,966.54 MiB** and its index **2.341 MiB**. Each timed pass sampled 2,048 training images and 256 held-out images from that file (batch size 256, eight Adam updates). The table gives medians from two rounds in opposite order, using PyTorch 2.3.1, CUDA 12.1, h5py 3.11.0 and HDF5 1.14.2.

| Input path | Cold train + validation | Cached replay | Cold first update | Training images/s, cold / replay |
| --- | ---: | ---: | ---: | ---: |
| Original raw HDF5, four workers | **11.397 s** | 0.706 s | 4.583 s | 222 / 4,498 |
| Full LZ4 pack, HDF5 chunk lookup | 36.938 s | 23.448 s | 6.666 s | 62 / 98 |
| Same full LZ4 pack, mapped index | 13.584 s | **0.220 s** | **1.501 s** | 169 / 10,099 |

Changing only the packet lookup made the packed pass **2.72× faster cold** and **106.56× faster on replay**. Against the original raw loader, the indexed pass took **19.2% longer cold** and ran **3.21× faster on replay**. It read fewer bytes cold (166.0 vs 188.9 MiB) but spent more training time waiting for input (11.937 vs 8.967 s). The index locates each packet directly. Randomly sampled packets still occupy scattered positions in the full pack. All trials matched batch contents, order, losses, update counts and final weights. Cold passes began with zero selected image pages resident in the Linux file cache. Replays began with all selected pages resident and recorded zero storage reads. A full shuffled epoch on this pack remains unmeasured.

**Aurora, compact 64×64 subset on the same HDD.** An earlier trial packed only the 2,304 selected rows together. The original four-worker loader took **11.509 s** cold and **0.755 s** on replay. The packed LZ4/GPU benchmark took **3.759 s** and **0.205 s**, with identical inputs, losses and final model state. Creating this compact copy took **14.308 s**, making the first cold run **18.067 s** including preparation. The current single-reader source path took **14.082 s** cold and **0.323 s** on replay.

**Local desktop, G: HDD and RTX 3090 under WSL2.** The regular trainer prepared 2,045 training and 409 validation rows in 24.3 s including setup, then reused both packs in 0.056 s in the same process. Second-epoch training and validation took 1.013 s with reused packs and 0.919 s with four raw workers. Both paths matched losses and model weights across two epochs. Host cache residency was uncontrolled in this desktop comparison.

### PyTorch CUDA training options

The image trainer supports two FP32 configurations worth timing separately on Linux.

| Configuration on the argument object passed to `train` | What it changes |
| --- | --- |
| `args.compile_model = True` | Compiles the model in place with PyTorch's default compiler. The first pass pays compilation overhead. Validation or a different batch shape can trigger another compilation. |
| `args.channels_last = True`, `args.fused_adam = True`, `args.cudnn_benchmark = True` | Uses channels-last memory for images and convolution weights, PyTorch's fused Adam optimizer, and cuDNN algorithm selection. Input tensors still have logical shape `(N, 5, H, W)`. Each setting is independently selectable. |

All four options default to `False`. On an RTX 3090 with PyTorch 2.5.1 under Ubuntu WSL2, each configuration improved median warm training throughput by about 5% on 64×64 images. The first compiled pass took about 39 seconds, compared with 5 seconds for eager execution. Measure setup and steady-state time separately, and compare validation metrics on your actual training run. Different FP32 kernels can round differently. [PyTorch memory formats](https://docs.pytorch.org/tutorials/intermediate/memory_format_tutorial.html)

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
