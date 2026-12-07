import argparse
import io
import os
import sys
from pathlib import Path

import soundfile as sf
import torch
import torch.nn as nn
import torch.optim as optim
import torchaudio.transforms as T
from torch.utils.data import DataLoader, Dataset, Subset

# Allow running directly as `python models/train_colab.py` or `python -m models.train_colab`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.audio_processing import AudioFeatureExtractor, SAMPLE_RATE
from src.model import VocalSentinelClassifier

DEFAULT_WEIGHTS_PATH = Path(__file__).resolve().parent / "vocal_sentinel_weights.pth"
DEFAULT_REAL_LITE_DATASET = "SpeechAntiSpoofingBenchmarks/ASVspoof2019_LA"
TARGET_SAMPLES = SAMPLE_RATE * 2  # 2-second fixed window for batched training


def _decode_audio_to_tensor(audio: dict) -> tuple[torch.Tensor, int]:
    """Decode a Hugging Face Audio dict (raw bytes or array) into (waveform, sample_rate)."""
    if audio.get("array") is not None:
        waveform = torch.tensor(audio["array"], dtype=torch.float32)
        sr = int(audio.get("sampling_rate") or SAMPLE_RATE)
        return waveform, sr

    audio_bytes = audio.get("bytes")
    if audio_bytes is not None:
        arr, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
        return torch.from_numpy(arr), int(sr)

    raise ValueError("Audio item contains neither 'array' nor 'bytes'.")


def _preprocess_waveform(
    waveform: torch.Tensor,
    sr: int,
    extractor: AudioFeatureExtractor,
    resamplers: dict[int, T.Resample],
) -> torch.Tensor:
    """Convert waveform to 2-second mono 16 kHz tensor and extract Mel-Spectrogram."""
    if waveform.dim() > 1:
        waveform = waveform.mean(dim=-1 if waveform.shape[-1] <= 2 else 0)
    if sr != SAMPLE_RATE:
        if sr not in resamplers:
            resamplers[sr] = T.Resample(orig_freq=sr, new_freq=SAMPLE_RATE)
        waveform = resamplers[sr](waveform)

    waveform = _fix_waveform_length(waveform, TARGET_SAMPLES)
    return extractor.waveform_to_mel_spectrogram(waveform)


def _fix_waveform_length(waveform: torch.Tensor, target_samples: int = TARGET_SAMPLES) -> torch.Tensor:
    """Convert to mono [samples] and pad or crop to target_samples."""
    if waveform.dim() > 1:
        waveform = waveform.mean(dim=0)
    num_samples = waveform.shape[-1]
    if num_samples < target_samples:
        waveform = torch.nn.functional.pad(waveform, (0, target_samples - num_samples))
    elif num_samples > target_samples:
        waveform = waveform[:target_samples]
    return waveform


class LocalSampleAudioDataset(Dataset):
    """Lightweight in-memory procedural dataset for fast, zero-storage local training."""

    def __init__(self, num_samples: int = 200, seed: int = 42):
        self.extractor = AudioFeatureExtractor()
        self.samples = []
        rng = torch.Generator().manual_seed(seed)
        t = torch.linspace(0, TARGET_SAMPLES / SAMPLE_RATE, TARGET_SAMPLES)

        for idx in range(num_samples):
            label = idx % 2  # 0: authentic-like, 1: synthetic-like
            f0 = float(torch.empty(1).uniform_(95.0, 260.0, generator=rng).item())

            if label == 0:
                # Natural-like speech proxy: pitch jitter, rich harmonics, smooth amplitude envelope, breath noise
                jitter = 1.0 + 0.015 * torch.sin(2 * torch.pi * 5.5 * t)
                envelope = 0.5 + 0.5 * torch.sin(2 * torch.pi * 2.2 * t + float(torch.rand(1, generator=rng)))
                waveform = (
                    0.55 * torch.sin(2 * torch.pi * f0 * jitter * t)
                    + 0.30 * torch.sin(2 * torch.pi * 2.0 * f0 * jitter * t)
                    + 0.15 * torch.sin(2 * torch.pi * 3.0 * f0 * jitter * t)
                ) * envelope
                waveform = waveform + 0.04 * torch.randn(TARGET_SAMPLES, generator=rng)
            else:
                # Synthetic-like proxy: rigid phase-locked harmonics, high-frequency vocoder buzz, metallic AM
                carrier = torch.sin(2 * torch.pi * f0 * t) + 0.45 * torch.sin(2 * torch.pi * 4.0 * f0 * t)
                buzz = 0.25 * torch.sign(torch.sin(2 * torch.pi * 3200.0 * t))
                metallic_am = 0.65 + 0.35 * torch.sin(2 * torch.pi * 48.0 * t)
                waveform = carrier * metallic_am + buzz + 0.01 * torch.randn(TARGET_SAMPLES, generator=rng)

            waveform = waveform / (waveform.abs().max() + 1e-6)
            spec = self.extractor.waveform_to_mel_spectrogram(waveform)
            self.samples.append((spec, label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


class ColabAudioDataset(Dataset):
    """Hugging Face ASVspoof2021_DF dataset aligned with AudioFeatureExtractor."""

    def __init__(self, split: str = "train[:500]"):
        try:
            from datasets import load_dataset
        except ImportError:
            os.system(f"{sys.executable} -m pip install -q datasets huggingface_hub")
            from datasets import load_dataset

        self.dataset = load_dataset("SpeechAntiSpoofingBenchmarks/ASVspoof2021_DF", split=split)
        self.extractor = AudioFeatureExtractor()
        self._resamplers = {}

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        audio = item["audio"]
        waveform = torch.tensor(audio["array"], dtype=torch.float32)
        sr = audio.get("sampling_rate", SAMPLE_RATE)

        if waveform.dim() > 1:
            waveform = waveform.mean(dim=-1 if waveform.shape[-1] <= 2 else 0)
        if sr != SAMPLE_RATE:
            if sr not in self._resamplers:
                self._resamplers[sr] = T.Resample(orig_freq=sr, new_freq=SAMPLE_RATE)
            waveform = self._resamplers[sr](waveform)

        waveform = _fix_waveform_length(waveform, TARGET_SAMPLES)
        spec = self.extractor.waveform_to_mel_spectrogram(waveform)
        label = int(item["label"])
        return spec, label


class StreamingRealLiteDataset(Dataset):
    """Streams a balanced subset of authentic/synthetic speech without caching to disk."""

    def __init__(
        self,
        dataset_name: str = DEFAULT_REAL_LITE_DATASET,
        split: str = "test",
        samples_per_class: int = 500,
    ):
        from datasets import Audio, load_dataset

        self.extractor = AudioFeatureExtractor()
        self._resamplers: dict[int, T.Resample] = {}
        self.samples: list[tuple[torch.Tensor, int]] = []
        self.class_indices: dict[int, list[int]] = {0: [], 1: []}

        stream = load_dataset(dataset_name, split=split, streaming=True)
        stream = stream.cast_column("audio", Audio(decode=False))

        counts = {0: 0, 1: 0}
        print(
            f"[VocalSentinel] Streaming {samples_per_class} authentic + "
            f"{samples_per_class} synthetic samples from {dataset_name} ({split})..."
        )
        for item in stream:
            label = int(item["label"])
            if label not in counts or counts[label] >= samples_per_class:
                continue

            waveform, sr = _decode_audio_to_tensor(item["audio"])
            spec = _preprocess_waveform(waveform, sr, self.extractor, self._resamplers)

            idx = len(self.samples)
            self.samples.append((spec, label))
            self.class_indices[label].append(idx)
            counts[label] += 1

            total_collected = counts[0] + counts[1]
            if total_collected % 200 == 0:
                print(
                    f"[VocalSentinel] Collected {total_collected}/{samples_per_class * 2} "
                    f"(authentic={counts[0]}, synthetic={counts[1]})"
                )

            if counts[0] >= samples_per_class and counts[1] >= samples_per_class:
                break

        if counts[0] < samples_per_class or counts[1] < samples_per_class:
            raise RuntimeError(
                f"Stream ended early: collected authentic={counts[0]}, synthetic={counts[1]}"
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def _stratified_split(
    dataset: StreamingRealLiteDataset, val_ratio: float = 0.2, seed: int = 42
) -> tuple[Subset, Subset]:
    """Create deterministic, class-balanced train and validation subsets."""
    rng = torch.Generator().manual_seed(seed)
    train_indices: list[int] = []
    val_indices: list[int] = []

    for label in (0, 1):
        indices = list(dataset.class_indices[label])
        perm = torch.randperm(len(indices), generator=rng).tolist()
        shuffled = [indices[i] for i in perm]
        val_count = max(1, int(len(shuffled) * val_ratio))
        val_indices.extend(shuffled[:val_count])
        train_indices.extend(shuffled[val_count:])

    return Subset(dataset, train_indices), Subset(dataset, val_indices)


def _evaluate(
    model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device
) -> tuple[float, float]:
    """Compute average loss and accuracy (%) on a DataLoader."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            total_loss += loss.item()
            correct += (out.argmax(dim=1) == y).sum().item()
            total += y.size(0)
    avg_loss = total_loss / max(len(loader), 1)
    acc = 100.0 * correct / max(total, 1)
    return avg_loss, acc


def train_model(
    mode: str = "local",
    epochs: int = 5,
    batch_size: int = 16,
    num_samples: int = 200,
    split: str = "train[:500]",
    dataset_name: str = DEFAULT_REAL_LITE_DATASET,
    samples_per_class: int = 500,
    output_path: Path = DEFAULT_WEIGHTS_PATH,
):
    device = torch.device("cpu" if mode == "real-lite" else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[VocalSentinel] Training mode={mode}, target={device}")

    val_loader = None
    if mode == "local":
        train_dataset = LocalSampleAudioDataset(num_samples=num_samples)
    elif mode == "colab":
        train_dataset = ColabAudioDataset(split=split)
    elif mode == "real-lite":
        full_dataset = StreamingRealLiteDataset(
            dataset_name=dataset_name,
            split="test",
            samples_per_class=samples_per_class,
        )
        train_dataset, val_dataset = _stratified_split(full_dataset, val_ratio=0.2, seed=42)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        print(
            f"[VocalSentinel] Split dataset: {len(train_dataset)} train, "
            f"{len(val_dataset)} validation"
        )
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    model = VocalSentinelClassifier().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    best_val_acc = -1.0
    best_val_loss = float("inf")
    final_val_acc = None

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            correct += (out.argmax(dim=1) == y).sum().item()
            total += y.size(0)

        train_loss = total_loss / max(len(train_loader), 1)
        train_acc = 100.0 * correct / max(total, 1)

        if val_loader is not None:
            val_loss, val_acc = _evaluate(model, val_loader, criterion, device)
            final_val_acc = val_acc
            print(
                f"Epoch {epoch+1}/{epochs} - "
                f"Train Loss: {train_loss:.4f} - Train Acc: {train_acc:.1f}% - "
                f"Val Loss: {val_loss:.4f} - Val Acc: {val_acc:.1f}%"
            )
            if val_acc > best_val_acc or (val_acc == best_val_acc and val_loss < best_val_loss):
                best_val_acc = val_acc
                best_val_loss = val_loss
                torch.save(model.state_dict(), output_path)
                print(
                    f"[VocalSentinel] Saved best checkpoint (Val Acc: {best_val_acc:.1f}%) "
                    f"to {output_path}"
                )
        else:
            print(f"Epoch {epoch+1}/{epochs} - Loss: {train_loss:.4f} - Acc: {train_acc:.1f}%")

    if val_loader is None:
        torch.save(model.state_dict(), output_path)
        print(f"[VocalSentinel] Saved trained weights to {output_path}")
    else:
        print(
            f"[VocalSentinel] Training complete. Best Val Acc: {best_val_acc:.1f}% | "
            f"Final Val Acc: {final_val_acc:.1f}%"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train VocalSentinelClassifier")
    parser.add_argument("--mode", choices=["local", "colab", "real-lite"], default="local")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-samples", type=int, default=200)
    parser.add_argument("--split", type=str, default="train[:500]")
    parser.add_argument("--dataset", type=str, default=DEFAULT_REAL_LITE_DATASET)
    parser.add_argument("--samples-per-class", type=int, default=500)
    parser.add_argument("--output", type=Path, default=DEFAULT_WEIGHTS_PATH)
    args = parser.parse_args()

    train_model(
        mode=args.mode,
        epochs=args.epochs,
        batch_size=args.batch_size,
        num_samples=args.num_samples,
        split=args.split,
        dataset_name=args.dataset,
        samples_per_class=args.samples_per_class,
        output_path=args.output,
    )
