"""HDF5 image training utilities: ResNet training loops, dataset creation, etc."""

import logging
import random
import sys
import warnings
from contextlib import ExitStack

import h5py
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

from .utils import calculate_loss
from .data_manage import HDF5ImageGenerator
from .hdd_window import HDDWindowDataLoader

GLOBAL_SEED = 42
_REDSHIFT_KEYS = {1: "specz_redshift", 2: "lp_zPDF_CLASSIC", 3: "z_truth"}


def set_seed(seed):
    """Set global seed for reproducibility of models."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_dataset_name(dataset_number):
    dataset_names = {
        1: "GalaxiesML",
        2: "TransferZ",
        3: "Combo"
    }
    return dataset_names[dataset_number]


def create_datasets(args, *, fraction=1.0, warm_cache=True):
    """Select the train and validation rows before warming the training working set."""
    size = getattr(args, "image_size", 64)
    galaxiesml_training_path = f'/data/HSC/HSC_v6/step2A/{size}x{size}/5x{size}x{size}_training.hdf5'
    galaxiesml_validation_path = f'/data/HSC/HSC_v6/step2A/{size}x{size}/5x{size}x{size}_validation.hdf5'

    transferz_training_path = f'/data3/HSC/HSC_COSMOS/v7/transferz_5x{size}x{size}_TRAINING.h5'
    transferz_validation_path = f'/data3/HSC/HSC_COSMOS/v7/transferz_5x{size}x{size}_VALIDATION.h5'

    combo_training_path = f'/data3/HSC/HSC_COSMOS/v7/combo_5x{size}x{size}_TRAINING.h5'
    combo_validation_path = f'/data3/HSC/HSC_COSMOS/v7/combo_5x{size}x{size}_VALIDATION.h5'

    dataset_paths = {
        1: (galaxiesml_training_path, galaxiesml_validation_path),
        2: (transferz_training_path, transferz_validation_path),
        3: (combo_training_path, combo_validation_path)
    }
    dataset = getattr(args, "dataset", 1)
    try:
        training_dataset_path, validation_dataset_path = dataset_paths[dataset]
    except KeyError:
        raise ValueError("Please enter 1, 2, or 3 for dataset.")
    training_dataset_path = getattr(args, "train_path", None) or training_dataset_path
    validation_dataset_path = getattr(args, "validation_path", None) or validation_dataset_path
    fields = dict(input_key=getattr(args, "input_key", "image"),
                  target_key=getattr(args, "target_key", _REDSHIFT_KEYS[dataset]))
    train_dataset = HDF5ImageGenerator.from_fields(training_dataset_path, shuffle=True, **fields)
    val_dataset = HDF5ImageGenerator.from_fields(validation_dataset_path, mode="validation", **fields)
    train = subsample_dataset(train_dataset, fraction, seed=GLOBAL_SEED)
    validation = subsample_dataset(val_dataset, fraction, seed=GLOBAL_SEED + 1)
    if warm_cache and getattr(args, "warm_hdd_cache", False):
        warm_training_images(train, getattr(args, "hdd_cache_budget_mib", None))
    return train, validation


def warm_training_images(dataset, max_mib=None):
    if isinstance(dataset, torch.utils.data.Subset):
        return dataset.dataset.warm_cache(dataset.indices, max_mib=max_mib)
    return dataset.warm_cache(max_mib=max_mib)


def subsample_dataset(dataset, fraction, seed=GLOBAL_SEED):
    """Subsample a fraction of the given dataset."""
    if fraction >= 1.0:
        return dataset
    subset_size = int(len(dataset) * fraction)
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(dataset), size=subset_size, replace=False)
    return torch.utils.data.Subset(dataset, indices)


def _packed_cuda_loaders(args, datasets):
    """Prepare supported splits before the first update, decoding each at its native size."""
    mode = getattr(args, "hdf5_input", "auto")
    if mode not in ("auto", "raw"):
        raise ValueError("hdf5_input must be 'auto' or 'raw'")
    device = torch.device(getattr(args, "device", "cpu"))
    loaders = [None, None]
    if (mode == "raw" or device.type != "cuda" or sys.platform != "linux"
            or not torch.cuda.is_available()):
        return loaders

    from ..bench_chunk_gpu import ChunkDecoder
    from ..pack_hdf5 import prepare_packed, supports_packing
    from .packed_loader import PackedCUDADataLoader

    decode_stream = None
    for split, dataset in enumerate(datasets):
        base = dataset.dataset if isinstance(dataset, torch.utils.data.Subset) else dataset
        if not len(dataset) or base.X_key != "image" or base._row_maps or not supports_packing(base.src):
            continue
        with h5py.File(base.src, "r") as file:
            label = file[base.y_key]
            if label.shape not in ((len(base),), (len(base), 1)) or label.dtype.kind not in "fiu":
                continue
            image_shape = file["image"].shape[1:]
        try:
            decoder = ChunkDecoder(device, image_shape)
        except (OSError, RuntimeError, ImportError) as error:
            warnings.warn(f"CUDA LZ4 decoder unavailable; reading source HDF5: {error}",
                          RuntimeWarning, stacklevel=2)
            break
        rows = base._indices[dataset.indices] if dataset is not base else None
        try:
            packed = prepare_packed(base.src, rows=rows,
                                    cache_dir=getattr(args, "packed_cache_dir", None))
        except (ImportError, OSError) as error:
            warnings.warn(f"Could not prepare {base.src}; reading source HDF5: {error}",
                          RuntimeWarning, stacklevel=2)
            continue
        if decode_stream is None and getattr(args, "packed_decode_overlap", True):
            # Reuse CUDA allocations on one stream across splits and epochs.
            decode_stream = torch.cuda.Stream(device=decoder.device)
        loaders[split] = PackedCUDADataLoader(dataset, packed, decoder, shuffle=(split == 0),
                                              batch_size=args.batch_size, decode_stream=decode_stream)
    return loaders


def get_dataloaders(args):
    """Build the loaders, optionally reading shuffled training batches in HDD windows.

    With hdd_window_batches=N > 1, read the first batch alone, the next N-1 together,
    and then up to N at a time. This setting defaults to a single reader (num_workers=0).
    """
    window = getattr(args, "hdd_window_batches", 1)
    if isinstance(window, bool) or not isinstance(window, (int, np.integer)) or window < 1:
        raise ValueError("hdd_window_batches must be a positive integer")
    num_workers = getattr(args, "num_workers", 0 if window > 1 else 4)
    if window > 1 and num_workers != 0:
        raise ValueError("hdd_window_batches > 1 requires num_workers=0")
    prefetch_factor = getattr(args, "prefetch_factor", None)
    context = getattr(args, "multiprocessing_context", None)
    if num_workers == 0 and (prefetch_factor is not None or context is not None):
        raise ValueError("prefetch_factor and multiprocessing_context require num_workers > 0")

    loader_options = dict(batch_size=args.batch_size, num_workers=num_workers, pin_memory=True)
    if prefetch_factor is not None:
        if (isinstance(prefetch_factor, bool) or not isinstance(prefetch_factor, (int, np.integer))
                or prefetch_factor < 1):
            raise ValueError("prefetch_factor must be a positive integer")
        loader_options["prefetch_factor"] = int(prefetch_factor)
    if context is not None:
        loader_options["multiprocessing_context"] = context

    train_dataset, val_dataset = create_datasets(args, fraction=getattr(args, "data_fraction", 1.0),
                                                warm_cache=False)
    train_loader, val_loader = _packed_cuda_loaders(args, (train_dataset, val_dataset))

    if train_loader is None:
        if getattr(args, "warm_hdd_cache", False):
            warm_training_images(train_dataset, getattr(args, "hdd_cache_budget_mib", None))
        if window > 1:
            train_loader = HDDWindowDataLoader(train_dataset, shuffle=True, hdd_window_batches=int(window),
                                               hdd_window_mib=getattr(args, "hdd_window_mib", 160),
                                               **loader_options)
        else:
            train_loader = DataLoader(train_dataset, shuffle=True, **loader_options)
    if val_loader is None:
        val_loader = DataLoader(val_dataset, shuffle=False, **loader_options)
    return train_loader, val_loader


def setup_optimizer_and_scheduler(model, args):
    adam_options = {"fused": True} if _cuda_option(args, "fused_adam") else {}
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4, **adam_options)
    print("Initializing optimizer...")
    if args.scheduler:
        scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=5)
        print("Initializing scheduler...")
    else:
        scheduler = None
    return optimizer, scheduler


def load_checkpoint_if_available(model, args):
    best_val_loss = float('inf')
    if args.checkpoint:
        model = torch.load(args.checkpoint)
    print(f"Loading model from checkpoint: {args.checkpoint}")
    return 0, float('inf')


def _loss_total(device):
    # Retain Python float precision. MPS has no float64 device tensors.
    device = torch.device(device)
    return torch.zeros((), dtype=torch.float64, device="cpu" if device.type == "mps" else device)


def _cuda_option(args, name):
    enabled = getattr(args, name, False)
    if enabled and torch.device(args.device).type != "cuda":
        raise ValueError(f"{name} requires a CUDA device")
    return enabled


def _move_images(images, device, channels_last):
    if channels_last:
        if images.ndim != 4:
            raise ValueError("channels_last requires a four-dimensional NCHW image batch")
        return images.to(device, non_blocking=True, memory_format=torch.channels_last)
    return images.to(device, non_blocking=True)


def _custom_loss(args, loader):
    loss_fn = getattr(args, "loss_fn", None)
    if loss_fn is not None:
        return loss_fn
    dataset = getattr(loader, "dataset", None)
    while isinstance(dataset, torch.utils.data.Subset):
        dataset = dataset.dataset
    key = getattr(args, "target_key", None)
    if isinstance(dataset, HDF5ImageGenerator) and dataset.validate_fields:
        key = dataset.y_key
    if key is not None and key not in _REDSHIFT_KEYS.values():
        raise ValueError(f"Set args.loss_fn for target {key!r} to avoid redshift clipping and loss")
    return None


def _batch_loss(outputs, labels, loss_fn, *, training):
    if outputs.ndim == labels.ndim + 1 and outputs.shape[1] == 1:
        outputs = outputs.squeeze(1)
    if loss_fn is not None:
        return loss_fn(outputs, labels)
    if training:
        labels = torch.clamp(labels, 0, 4)
    return calculate_loss(labels, outputs)


def train_one_epoch(model, loader, optimizer, args, epoch):
    loss_fn = _custom_loss(args, loader)
    model.train()
    device = args.device
    channels_last = _cuda_option(args, "channels_last")
    total_loss = _loss_total(device)
    for images, labels in tqdm(loader):
        images = _move_images(images, device, channels_last)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad()
        loss = _batch_loss(model(images), labels, loss_fn, training=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss.add_(loss.detach().to(total_loss.device))

    avg_loss = total_loss.item() / len(loader)
    logging.info(f"Epoch {epoch+1} - Average Training Loss: {avg_loss:.4f}")
    return avg_loss


def validate(model, loader, args, epoch):
    loss_fn = _custom_loss(args, loader)
    model.eval()
    device = args.device
    channels_last = _cuda_option(args, "channels_last")
    total_loss = _loss_total(device)
    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Validation"):
            images = _move_images(images, device, channels_last)
            labels = labels.to(device, non_blocking=True)
            loss = _batch_loss(model(images), labels, loss_fn, training=False)
            total_loss.add_(loss.to(total_loss.device))
    avg_loss = total_loss.item() / len(loader)
    logging.info(f"Epoch {epoch+1} - Average Validation Loss: {avg_loss:.4f}")
    return avg_loss


def _train_model_core(args, model, example_input=None, log_to_mlflow=True, return_ema=False):
    options = {name: _cuda_option(args, name)
               for name in ("compile_model", "channels_last", "fused_adam", "cudnn_benchmark")}
    if log_to_mlflow:
        import mlflow

        mlflow.log_params(options)

    previous_benchmark = torch.backends.cudnn.benchmark
    try:
        set_seed(GLOBAL_SEED)
        if options["cudnn_benchmark"]:
            torch.backends.cudnn.benchmark = True
        if options["channels_last"]:
            model = model.to(args.device, memory_format=torch.channels_last)
        else:
            model = model.to(args.device)
        if options["compile_model"]:
            model.compile()
        with ExitStack() as readers:
            loaders = get_dataloaders(args)
            for loader in loaders:
                dataset = getattr(loader, "dataset", None)
                while isinstance(dataset, torch.utils.data.Subset):
                    dataset = dataset.dataset
                if isinstance(dataset, HDF5ImageGenerator):
                    readers.callback(dataset.close)
            return _fit_model(args, model, log_to_mlflow, return_ema, *loaders)
    finally:
        if options["cudnn_benchmark"]:
            torch.backends.cudnn.benchmark = previous_benchmark


def _fit_model(args, model, log_to_mlflow, return_ema, train_loader, val_loader):
    if log_to_mlflow:
        import mlflow.pytorch

    optimizer, scheduler = setup_optimizer_and_scheduler(model, args)
    start_epoch = 0
    best_val_loss = float('inf')
    train_losses, val_losses, ema_val_losses = [], [], []
    best_ema_val_loss = float('inf')
    best_ema_epoch = -1
    best_val_epoch = -1
    patience_counter = 0
    patience = 20
    alpha = 2/11  # to look over past 10 epochs for EMA

    for epoch in range(start_epoch, start_epoch + args.epochs):
        train_loss = train_one_epoch(model, train_loader, optimizer, args, epoch)
        val_loss = validate(model, val_loader, args, epoch)

        if args.scheduler:
            scheduler.step(val_loss)

        current_lr = optimizer.param_groups[0]['lr']
        train_losses.append(train_loss)
        val_losses.append(val_loss)

        # EMA tracking
        if len(ema_val_losses) == 0:
            ema_val_loss = val_loss
        else:
            ema_val_loss = alpha * ema_val_losses[-1] + (1 - alpha) * val_loss
        ema_val_losses.append(ema_val_loss)

        # Logging
        if log_to_mlflow:
            mlflow.log_metric("train_loss", train_loss, step=epoch)
            mlflow.log_metric("val_loss", val_loss, step=epoch)
            mlflow.log_metric("ema_val_loss", ema_val_loss, step=epoch)
            mlflow.log_metric("learning_rate", current_lr, step=epoch)

        # Save best raw model
        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss
            best_val_epoch = epoch
            if log_to_mlflow:
                mlflow.pytorch.log_model(
                    model,
                    artifact_path="best_model",
                    registered_model_name=args.run_name if hasattr(args, "run_name") else None,
                )

        # Save best EMA model
        is_best_ema = ema_val_loss < best_ema_val_loss
        if is_best_ema:
            best_ema_val_loss = ema_val_loss
            best_ema_epoch = epoch
            patience_counter = 0
            if log_to_mlflow:
                mlflow.pytorch.log_model(
                    model,
                    artifact_path="best_ema_model",
                    registered_model_name=args.run_name if hasattr(args, "run_name") else None,
                )
        else:
            patience_counter += 1

        # Periodic checkpoint
        if (epoch + 1) % args.save_frequency == 0 and log_to_mlflow:
            mlflow.pytorch.log_model(model, artifact_path=f"checkpoint_epoch_{epoch+1}")

        if args.early_stopping and patience_counter >= patience:
            print(f"Early stopping at epoch {epoch} (patience={patience})")
            break

    if log_to_mlflow:
        mlflow.log_metric("num_epochs_trained", len(val_losses))
        mlflow.log_metric("final_raw_val_loss", val_losses[-1])
        mlflow.log_metric("best_val_loss", best_val_loss)
        mlflow.log_metric("best_val_loss_epoch", best_val_epoch)
        mlflow.log_metric("best_ema_val_loss", best_ema_val_loss)
        mlflow.log_metric("best_ema_loss_epoch", best_ema_epoch)

    return best_ema_val_loss if return_ema else best_val_loss


def _default_model():
    from torchvision.models import resnet18

    torch.manual_seed(GLOBAL_SEED)
    model = resnet18(weights=None, num_classes=1)
    model.conv1 = nn.Conv2d(5, 64, kernel_size=7, stride=2, padding=3, bias=False)
    nn.init.kaiming_normal_(model.conv1.weight, mode="fan_out", nonlinearity="relu")
    return model


def train(args, model=None, mlflow_uri="http://localhost:8080"):
    import mlflow

    if model is None:
        model = _default_model()
    if not args.nested:
        mlflow.set_tracking_uri(mlflow_uri)
        mlflow.set_experiment(args.run_name)

    with mlflow.start_run(run_name=args.run_name, nested=args.nested):
        example_input = torch.randn(1, 5, 64, 64).cpu().numpy()
        hidden_dims = args.hidden_dims if hasattr(args, 'hidden_dims') else [512, 256]
        dropout_rate = args.dropout_rate
        activation = args.activation

        mlflow.log_params({
            'dataset': get_dataset_name(args.dataset),
            'batch_size': args.batch_size,
            'learning_rate': args.lr,
            'epochs': args.epochs,
            'scheduler': args.scheduler,
            'checkpoint': args.checkpoint or '',
            'run_name': args.run_name,
            'image_size': args.image_size,
            'model_description': args.model_description,
            'transfer_learn': args.transfer_learn,
            'activation': args.activation,
            'dropout_rate': args.dropout_rate,
            'hidden_dims': str(hidden_dims)
        })

        if args.lora_flag:
            from .transfer import set_up_for_lora

            model = set_up_for_lora(model, args)

        if args.transfer_learn:
            from .transfer import set_up_for_traditional_transfer

            model = set_up_for_traditional_transfer(model, args)

        return _train_model_core(args, model, example_input=example_input, log_to_mlflow=True, return_ema=True)
