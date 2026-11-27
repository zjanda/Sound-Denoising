# Retrospective: why the first version did not denoise

The first version of this project trained two waveform U-Net variants on VoiceBank-DEMAND
and reported, in the README, an SI-SDR "improvement" of **-5.10 dB** (`AudioUNet_v1`) and
**-35.31 dB** (`AudioUNet_v2`): both models made the audio *worse* than the noisy input.
This document records what went wrong, using the archived notebooks in
`notebooks/archive/` as evidence, a way of working that would have caught each problem
early, and what to try next.

## What went wrong

### 1. Every training pair was misaligned (the main bug)

`AudioDataset.__getitem__` loaded both files and then called `_random_or_center_crop`
separately on each:

```python
noisy_waveform = self._random_or_center_crop(noisy_waveform, self.segment_length)
clean_waveform = self._random_or_center_crop(clean_waveform, self.segment_length)
```

Each call drew its own `random.randint(0, T - length)`, so the 2 s noisy segment and the 2 s
"clean target" came from different parts of the utterance. The best a model can do with
such pairs is predict something close to the average of unrelated speech, i.e. near silence
with roughly the right level. No architecture or loss can fix this. Both archived notebooks
built their datasets with `segment_ms=2000` through this class, so every reported number
(losses, "accuracy", SI-SDRi) came from misaligned data, including the test pair used for the
-5.10 / -35.31 dB figures.

*Fix:* one crop position per item, the same region read from both files
(`src/data/dataset.py`), and `test_random_crop_keeps_noisy_and_clean_aligned`, which fails on
the old code.

### 2. The models could not see enough context

- `AudioUNet_v1` is eight kernel-3 convolutions at full resolution with no down-sampling and
  no skip connections: a receptive field of 17 samples, about 1 ms at 16 kHz. It ended in a
  `Tanh`, and its constructor called `super().__init__()` twice.
- `AudioUNet_v2` down-samples three times by 2 but has no skip connections; its receptive
  field is still only 82 samples (about 5 ms), and fine detail lost in the encoder cannot be
  recovered.

Speech structure (pitch periods, phonemes, syllables) spans roughly 5 to 300 ms; noise has to
be told apart from speech over at least that range. The name "U-Net" was used, but the
defining U-Net feature (encoder features concatenated into the decoder) was missing; the old
README even claimed "skip connections".

*Fix:* `AudioUNet_v3` (strided encoder to 1/256 resolution, dilated bottleneck, skips at
every scale, zero-initialised residual head so the untrained model is the identity).

### 3. Training and validation used different losses

`train_model` did

```python
if hasattr(model, 'loss_fn') and model.loss_fn is not None:
    loss_fn = model.loss_fn
```

while `evaluate_model` only used `model.loss_fn` when no loss was passed. In
`train.ipynb` the model was built with `loss_fns=[si_sdr_loss, gain_loss_rms_db]`,
`weights=[1.0, 10.0]`, and both loops were called with the same `loss_fn`, so training
silently optimised the model's own SI-SDR + gain loss while "validation loss" measured the
other one. The two curves were not comparable, and early stopping watched a quantity the
optimiser was not minimising.

*Fix:* the loss is always an explicit argument (default `denoise_loss`) and `train.py` uses
the same one for both; the model's `loss_fn` is `None` unless loss functions were given.

### 4. The optimisation and the metrics were broken in the notebooks

- `model_tuning.ipynb` wrapped both models in
  `ModelWrapper(..., step_size=1, gamma=0.25)`, i.e. `StepLR` that **quarters the learning
  rate every epoch**. Starting at 1e-3, the rate is below 1e-6 after five epochs, so training
  effectively stopped after a few epochs whatever the data said. The recorded best validation
  losses were at epoch 6 (v1) and epoch 4 (v2) of 10. (`train.ipynb` used
  `StepLR(step_size=10, gamma=0.1)` for a 5-epoch run, which never stepped.)
- Both notebooks evaluated with `compute_accuracy`: the percentage of samples whose absolute
  error is below 0.05. Most speech samples are small, so outputting silence scores highly;
  this number says nothing about denoising quality.
- `model_tuning.ipynb` defines `neg_si_sdr = lambda pred, target: -si_sdr_loss(pred, target)`
  as a loss term. `si_sdr_loss` already returns *negative* SI-SDR, so this would have
  rewarded distortion. (In the run that is recorded it was not wired into the models, which
  were built without `loss_fns`, but it was set up as the intended combined loss.)
- The SI-SDRi figures were computed on a single test example (`next(iter(test_loader))`),
  from the misaligned dataset, without a baseline.

*Fix:* AdamW + `ReduceLROnPlateau(factor=0.5, patience=3)` driven by validation loss;
validation SI-SDR improvement every epoch; full-test-set evaluation with SI-SDR, SNR, STOI
and optional PESQ, always shown next to the unprocessed noisy input.

### 5. Evaluation did not evaluate, and nothing was saved

`src/training/evaluate.py` built a fresh, **untrained** `AudioUNet_v1` and fed it mel
spectrograms (from the committed 33 MB `processed_dataset.pt`) flattened into a 1-D
"waveform" of 128 x 63 values. A waveform model on a flattened spectrogram is meaningless,
and an untrained model measures nothing. No code saved or loaded checkpoints, so trained
weights were lost when the notebook kernel stopped.

*Fix:* `evaluate.py` loads a checkpoint and runs full utterances; `save_checkpoint` /
`load_checkpoint` store weights with the model name, config and sample rate; training writes
`best.pt` and resumable `last.pt` every epoch.

### 6. Data-loading defaults hid problems and wasted data

`get_dataloader` defaulted to `debug=True`, which forced `num_workers=0` (slow, and the
worker code path was never exercised), and always used `drop_last=True`, which silently
dropped part of the validation and test sets.

*Fix:* `debug=False`, `drop_last` defaults to `shuffle` (training only).

### 7. Importing the training package required a display

`src/training/__init__.py` imported `TkLossPlotter`, which imports `tkinter` and calls
`matplotlib.use("TkAgg")`. Any headless use (tests, a server, a remote GPU box) failed or
had its plotting backend changed just by importing the package. Its documented
`stop(save_snapshot=True)` call did not match the method's signature.

*Fix:* lazy loading through module `__getattr__`; the call fixed; training plots use Agg.

### 8. Repository hygiene

Hard-coded `D:/` paths (and `get_data_dir()` that `os.chdir`'d up the tree until it found
the workspace file), committed `__pycache__/` directories, two copies of a manifest with
absolute paths, and a 33 MB tensor in git.

*Fix:* `--data-dir` / `VOICEBANK_DEMAND_DIR` / workspace-file lookup without changing the
working directory, `reroot_manifest` for moved datasets, and a `.gitignore` for caches,
weights, runs and data.

## A way of working that would have caught this

Each step below is cheap and would have exposed at least one of the problems above within
minutes, long before any GPU time was spent.

1. **Decide the metric and the baselines first.** Before training, compute SI-SDR of the
   unprocessed noisy input against the clean target over the test set (and of an identity
   "model"). Any model must beat that; a negative SI-SDR *improvement* means "worse than doing
   nothing", which is the first thing the old numbers said. An "accuracy" percentage would not
   have survived this step.
2. **Look at and listen to the data the model actually sees.** Pull a few `(noisy, clean)`
   items *from the DataLoader*, not from the files, plot them on one axis and listen to them.
   Misaligned crops are obvious by ear and by eye; their SI-SDR is far below the per-file
   value. Automate it: `noisy - clean` should look like noise, not like speech.
3. **Overfit one batch.** Train on a single fixed batch until the loss is near zero. If the
   model cannot memorise eight examples, the data, the loss or the model is broken. With
   misaligned pairs the targets are inconsistent, so this would have stalled.
4. **Start from a known design.** Waveform U-Nets with strided encoders and skip connections
   (Wave-U-Net, Demucs) are well established for this task. Reproduce a standard design
   first; compute its receptive field; then change it.
5. **Read the curves.** Plot training loss, validation loss, learning rate and validation
   SI-SDRi per epoch. A learning rate that drops 4x per epoch, train and validation losses on
   different scales, or a validation metric that never rises are all visible in one figure.
6. **Change one thing at a time.** The notebooks changed architecture, loss weights,
   scheduler and data handling together, so no result could be attributed to any change.
   Keep a fixed configuration (`config.json`), change one setting, compare with the same
   metric on the same split.
7. **Automate the checks.** Turn each of the above into a test that runs in seconds on
   synthetic data: crop alignment, identity at initialisation, loss sanity (zero for identical
   inputs, lower for better estimates, known SI-SDR values), shape for odd lengths, checkpoint
   round-trip, and a tiny end-to-end train -> resume -> evaluate -> denoise run. The suite in
   `tests/` does this; the misalignment bug cannot come back without a test failing.

## Next model improvements (in order)

1. **Measure v3 on VoiceBank-DEMAND** against the noisy baseline (SI-SDR, STOI, PESQ) and
   record it in the README. Everything below should be judged against that number, one change
   at a time.
2. **Tune the loss.** Try adding an SI-SDR term to `denoise_loss` and compare the weight of
   the multi-resolution STFT term; check perceptual metrics as well as SI-SDR, since they can
   disagree.
3. **Longer training crops and more data variety.** Longer segments (3-4 s), more aggressive
   SNR augmentation, and remixing noise from one utterance with speech from another
   (noise-swapping between pairs) to reduce overfitting to the 28 training speakers.
4. **Bigger or wider bottleneck context.** A small sequence model (LSTM or a few
   transformer/attention layers) at the 1/256-resolution bottleneck, as in Demucs, to model
   context over seconds.
5. **Hybrid time-frequency model.** Predict a complex or magnitude mask on the STFT
   alongside the waveform residual, or move to a two-branch design; this usually helps
   stationary noise and hum.
6. **Causal variant for live use.** Causal (left-padded) convolutions and a streaming
   bottleneck so `live_denoise` matches offline quality at low latency; measure latency and
   real-time factor.
7. **Export and deployment.** ONNX export, reduced precision, and a real-time-factor
   benchmark on CPU for the `Denoiser` path.
