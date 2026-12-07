import numpy as np
import torch
import torchaudio
import torchaudio.transforms as T

SAMPLE_RATE = 16000
N_FFT = 1024
HOP_LENGTH = 512
N_MELS = 64
# 3x MaxPool2d(2, 2) requires >= 8 time frames: (8 - 1) * HOP_LENGTH + N_FFT
MIN_AUDIO_SAMPLES = 7 * HOP_LENGTH + N_FFT


class AudioFeatureExtractor:
    """Extracts Mel-Spectrogram features from live raw audio bytes or waveforms."""

    def __init__(self, sample_rate=SAMPLE_RATE, n_mels=N_MELS):
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.mel_spectrogram = T.MelSpectrogram(
            sample_rate=self.sample_rate,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            n_mels=self.n_mels,
        )
        self.amplitude_to_db = torchaudio.transforms.AmplitudeToDB()

    def bytes_to_tensor(self, audio_bytes: bytes) -> torch.Tensor:
        """Converts raw PCM audio bytes to a 1D-channeled [1, samples] float tensor."""
        audio_array = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32)
        audio_array /= 32768.0
        return torch.from_numpy(audio_array).unsqueeze(0)

    def waveform_to_mel_spectrogram(self, waveform: torch.Tensor) -> torch.Tensor:
        """Converts a [1, samples] or [samples] float waveform to [1, n_mels, time_steps]."""
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        if waveform.shape[-1] < MIN_AUDIO_SAMPLES:
            pad_amount = MIN_AUDIO_SAMPLES - waveform.shape[-1]
            waveform = torch.nn.functional.pad(waveform, (0, pad_amount))

        mel_spec = self.mel_spectrogram(waveform)
        log_mel_spec = self.amplitude_to_db(mel_spec)

        mean = log_mel_spec.mean()
        std = log_mel_spec.std() + 1e-6
        return (log_mel_spec - mean) / std

    def extract_mel_spectrogram(self, audio_bytes: bytes) -> torch.Tensor:
        """Transforms raw audio bytes into a normalized [1, 1, n_mels, time_steps] tensor."""
        waveform = self.bytes_to_tensor(audio_bytes)
        normalized_spec = self.waveform_to_mel_spectrogram(waveform)
        return normalized_spec.unsqueeze(0)


if __name__ == "__main__":
    extractor = AudioFeatureExtractor()
    dummy_pcm_bytes = (np.random.randn(16000) * 32767).astype(np.int16).tobytes()
    spectrogram = extractor.extract_mel_spectrogram(dummy_pcm_bytes)
    print(f"[VocalSentinel] Feature extraction test passed! Output tensor shape: {spectrogram.shape}")