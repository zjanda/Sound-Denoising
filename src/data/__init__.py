# Data package: audio I/O, manifests, datasets and the synthetic corpus.

from .audio_io import audio_info, load_audio, resample, save_audio
from .dataset import AudioDataset, pad_collate
from .manifest import (create_manifest, get_data_dir, load_manifest, reroot_manifest,
                       speaker_of, split_by_speaker)
from .synthetic import make_synthetic_dataset

__all__ = [
    'AudioDataset',
    'pad_collate',
    'audio_info',
    'load_audio',
    'resample',
    'save_audio',
    'create_manifest',
    'get_data_dir',
    'load_manifest',
    'reroot_manifest',
    'speaker_of',
    'split_by_speaker',
    'make_synthetic_dataset',
]
