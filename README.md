# Sound Denoising

A PyTorch speech denoiser that works directly on waveforms. It is trained on
[VoiceBank-DEMAND](https://datashare.ed.ac.uk/handle/10283/2791) (or on a built-in synthetic
dataset), and includes evaluation with standard metrics, a file/folder denoising command, and
a live microphone demo.

The first version of this project did not denoise anything; see
[docs/RETROSPECTIVE.md](docs/RETROSPECTIVE.md) for what went wrong and how it was fixed.

## Layout

```
src/
  data/
    audio_io.py        load/save/resample audio (soundfile + torchaudio.functional.resample)
    dataset.py         AudioDataset: aligned noisy/clean crops, padding, augmentation
    manifest.py        file pairing, speaker split, dataset location
    prepare.py         CLI: write a resampled (16 kHz) copy of the dataset
    synthetic.py       CLI/function: synthetic dataset in the VoiceBank-DEMAND layout
  models/
    model_classes.py   AudioUNet_v1, AudioUNet_v2 (original, kept for comparison), AudioUNet_v3
    checkpoint.py      build_model, save_checkpoint, load_checkpoint
  training/
    loss_functions.py  si_sdr, si_sdr_loss, spectral_l1, ...
    helpers.py         get_dataloader, denoise_loss, mr_stft_loss, train_model, evaluate_model
    metrics.py         SI-SDR, SNR, STOI (pystoi), PESQ (optional)
    train.py           CLI: training
    evaluate.py        CLI: test-set evaluation
    loss_plots.py      optional live Tk loss plotter
  inference/
    denoise.py         Denoiser, StreamingDenoiser, CLI
  demonstrative/
    data_visualization.py  waveform and spectrogram plots
    live_denoise.py        microphone -> model -> speakers (needs sounddevice)
    live_sound_visualizer.py
tests/                 pytest suite (runs on CPU on synthetic data)
notebooks/demo.ipynb   listen -> train -> evaluate -> listen
notebooks/archive/     the original notebooks and plots (historical, not expected to run)
docs/RETROSPECTIVE.md
```

## Install

Python 3.10 or newer.

```bash
git clone https://github.com/zjanda/Sound-Denoising.git
cd Sound-Denoising
python -m venv .venv
.venv/Scripts/activate        # Windows; on Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

For a CUDA build of PyTorch, install `torch`/`torchaudio` from the
[PyTorch index](https://pytorch.org/get-started/locally/) first. Optional extras:
`pip install pesq` (PESQ in evaluation), `pip install sounddevice` (live demo),
`pip install jupyter` (notebook).

Run the tests:

```bash
python -m pytest
```

## Data

### Synthetic (no download)

```bash
python -m src.data.synthetic --out-dir data/synthetic
```

writes 400 training and 40 test pairs of speech-like harmonic signals mixed with coloured
noise, mains hum and clicks, in the VoiceBank-DEMAND folder layout. `train --synthetic` does
this automatically. It is a pipeline check, not a substitute for real speech.

### VoiceBank-DEMAND

Download the 28-speaker training set and the test set (clean and noisy). The expected
layout is:

```
<data-dir>/clean_trainset_28spk_wav/p226_001.wav ...
<data-dir>/noisy_trainset_28spk_wav/p226_001.wav ...
<data-dir>/clean_testset_wav/p232_001.wav ...
<data-dir>/noisy_testset_wav/p232_001.wav ...
```

The files are 48 kHz. Make a 16 kHz copy once (the source is only read):

```bash
python -m src.data.prepare --data-dir D:/clean_noisy_sound_dataset --out-dir D:/vbd_16k
```

Commands take `--data-dir`. Without it the dataset location is read from the
`VOICEBANK_DEMAND_DIR` environment variable, then from the second folder listed in
`Sound_Denoising.code-workspace`.

Speakers `p226` and `p287` are held out of the training set for validation
(`--val-speakers`); the official test set (`testset_wav`, speakers `p232` and `p257`) is used
only by `evaluate`.

## Train

```bash
# pipeline sanity check on synthetic data
python -m src.training.train --synthetic --epochs 12 --out-dir runs/synthetic

# real data
python -m src.training.train --data-dir D:/vbd_16k --out-dir runs/v3

# continue an interrupted run (reads runs/v3/last.pt)
python -m src.training.train --data-dir D:/vbd_16k --out-dir runs/v3 --resume
```

Defaults: `AudioUNet_v3`, 2 s random crops at 16 kHz with gain/noise-level augmentation,
batch 16, AdamW (lr 3e-4, weight decay 1e-4), `ReduceLROnPlateau(factor=0.5, patience=3)`
(or `--scheduler cosine --warmup-epochs 2 --patience 100`, which is what `docs/EXPERIMENTS.md`
now recommends),
gradient clipping at 5, early stopping after 8 epochs without a better validation loss,
up to 50 epochs. The same loss (`denoise_loss`: time-domain L1 + MSE, multi-resolution STFT
magnitude and log-magnitude, a small level term) is used for training and validation, and
validation SI-SDR improvement is reported every epoch.

Each epoch writes to `--out-dir`: `best.pt`, `last.pt` (with optimizer/scheduler state for
`--resume`), `history.json`, `config.json` and `training_curves.png`. See
`python -m src.training.train --help` for all flags (`--max-samples`, `--steps-per-epoch`,
`--model v1|v2|v3`, `--base-channels`, `--depth`, `--num-workers`, ...). On Windows, use
`--num-workers 0` if DataLoader worker processes misbehave. Keep the 16 kHz data on an SSD:
from a spinning disk an epoch took about 4.5 minutes instead of about 30 seconds.

## Evaluate

```bash
python -m src.training.evaluate --checkpoint runs/v3/best.pt --data-dir D:/vbd_16k
```

Runs the model on full test utterances and prints a noisy / denoised / change table for
SI-SDR, SNR, STOI and (if `pesq` is installed) PESQ. Writes `metrics.json` (averages and
per-file values) and, for the first `--num-samples` files, the noisy/denoised/clean wavs and
a spectrogram comparison figure to `runs/v3/eval/` (or `--out-dir`).

## Denoise files

```bash
python -m src.inference.denoise recording.wav more_recordings/ --checkpoint runs/v3/best.pt --out-dir denoised
```

Accepts files and directories (searched recursively for `.wav`). Any length, sample rate and
channel count; long files are processed in overlapping, cross-faded chunks. From Python:

```python
from src.inference.denoise import Denoiser
dn = Denoiser.from_checkpoint('runs/v3/best.pt')
clean = dn.denoise(waveform, sample_rate)      # [T] or [C, T], tensor or numpy
dn.denoise_file('in.wav', 'out.wav')
```

## Live demo

```bash
pip install sounddevice
python -m src.demonstrative.live_denoise --checkpoint runs/v3/best.pt   # use headphones
```

Microphone audio is processed in blocks (`--block-ms`, default 100) with a context buffer
(`--context-seconds`); `--bypass` passes audio through unchanged for comparison and
`--list-devices` lists audio devices. The model is not causal, so live quality is lower than
offline, especially at small block sizes.

## The model

`AudioUNet_v3` is a 1-D U-Net on the raw waveform:

- stem convolution (kernel 7) to 32 channels;
- 4 encoder stages, each a strided convolution (kernel 8, stride 4) plus a kernel-3
  convolution, doubling channels (64, 128, 256, 512, capped by `max_channels`), so the
  bottleneck runs at 1/256 of the sample rate;
- a bottleneck of 3 residual blocks with dilations 1, 2, 4;
- a decoder of transposed convolutions; each stage is concatenated with the encoder features
  at the same resolution (skip connections) and fused by a kernel-3 convolution;
- a 1x1 output head, initialised to zero and **added to the input**, so the untrained model
  is exactly the identity and training starts from "do no harm".

GroupNorm and GELU are used throughout. The input is divided by its standard deviation and
the output multiplied back, so the model behaves the same at any recording level. Inputs of
any length are padded to a multiple of 256 and cropped back. About 7.5 M parameters at the
defaults (7,515,937).

`AudioUNet_v1` and `AudioUNet_v2` are the original models, kept for comparison. v1 has no
down-sampling and no skips (a receptive field of 17 samples, about 1 ms); v2 down-samples by
8 but has no skips (82 samples, about 5 ms). Both are too short-sighted for speech, whose structure spans tens to
hundreds of milliseconds.

## Results

Current model: `AudioUNet_v3` with `--base-channels 48` (10.4 M parameters), trained for 50
epochs with the cosine schedule on the 16 kHz copy of VoiceBank-DEMAND `trainset_28spk_wav`
(10,802 files; speakers p226 and p287, 770 files, held out for validation), chosen on the
validation set (experiment E5 in `docs/EXPERIMENTS.md`). Evaluated once on full utterances
of `testset_wav` (824 files, two unseen speakers) on November 30, 2026:

```bash
python -m src.training.train --data-dir data/vbd_16k --num-workers 0 --base-channels 48     --scheduler cosine --warmup-epochs 2 --patience 100 --seed 1 --out-dir runs/e5_w48_s1
python -m src.training.evaluate --checkpoint runs/e5_w48_s1/best.pt --data-dir data/vbd_16k
```

| Metric           | Noisy | Denoised | Change  | First model (7.5 M, Nov 27) |
|------------------|------:|---------:|--------:|----------------------------:|
| SI-SDR (dB)      | 8.444 |   18.855 | +10.411 | 18.794 |
| SNR (dB)         | 8.444 |   18.907 | +10.462 | 18.835 |
| STOI             | 0.921 |    0.945 |  +0.024 | 0.943 |
| PESQ (wide-band) | 1.972 |    2.851 |  +0.879 | 2.844 |

Notes:

- On the validation set the wider model beat the first one by about 0.2 dB, consistently
  over two seeds. On the test set the gain shrank to 0.06 dB SI-SDR and 0.01 PESQ, which is
  within run-to-run noise. Treat the two models as roughly equal on this test set.
- Training took 32 minutes (34 s per epoch) on one RTX 5090 with the data on an SSD.
- The noisy-input PESQ (1.97) matches the published figure for this test set.
- Nobody has done a listening test yet. The numbers say the output is closer to the clean
  reference; they do not by themselves say it sounds good.

## License

MIT; see [LICENSE](LICENSE).
