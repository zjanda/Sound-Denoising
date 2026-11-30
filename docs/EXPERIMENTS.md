# Experiment log

One entry per question. Each entry says what we expected *before* running, what we ran,
what we measured, and what we decided. Decisions are made on the **validation** set
(speakers p226 and p287, held out of training). The **test** set (`testset_wav`) is only
used once a configuration has been chosen, so that it stays an honest estimate.

All runs: `AudioUNet_v3` at defaults (7.52 M parameters), 16 kHz, 2-second crops,
batch 16, AdamW lr 3e-4, weight decay 1e-4, `denoise_loss`, augmentation on, 50 epochs
unless stated. "Val SI-SDRi" is the mean SI-SDR improvement on 2-second centre crops of
the validation files, so it is lower than the full-utterance test number.

## E0: baseline (November 27, 2026)

`python -m src.training.train --data-dir D:/vbd_16k --out-dir runs/v3` (plateau scheduler, seed 0).

- Best validation loss 0.0595 at epoch 50; val SI-SDRi +8.73 dB at that epoch.
- Test set: SI-SDR 8.44 -> 18.79 dB (+10.35), STOI 0.921 -> 0.943.
- Learning rate never dropped: `ReduceLROnPlateau(patience=3)` never saw 4 epochs in a
  row without a new best, because the validation loss kept creeping down. The curve was
  still falling at epoch 50.

## Infrastructure note: the data was on a spinning disk (November 30, 2026)

Before running anything new we timed one epoch. It took about 4.5 minutes, against 13
seconds for most of E0. Measured causes, in order:

1. `D:` is a 7200 rpm hard disk. During E0 the operating system cached the 2.2 GB of
   audio in RAM after the first few epochs (E0's epochs 1-4 took 237-384 s, then 13 s).
   Today other programs use most of the RAM, so the cache can't hold it and every epoch
   re-reads the disk. Fix: copied the data to the SSD (`data/vbd_16k`, ignored by git).
2. Separate data-loading processes (DataLoader workers) crashed or ran the GPU out of
   memory, because each one is a full Python + PyTorch process and the machine's memory
   commit was nearly exhausted. Measured cost of loading one training clip in the main
   process: 2.3 ms, so about 25 s per epoch. Fix for now: `--num-workers 0`.

Lesson: time the pipeline and find the bottleneck before changing the model. Here it was
the disk, not the GPU.

## E1-E3: does a decaying learning rate help, and is the difference bigger than noise?

**Question.** E0 never lowered its learning rate. A schedule that decays the rate to
almost zero (cosine) usually lets the model settle into a better minimum at the end of
training. Is that true here?

**Why three runs.** One run per setting can't separate a real effect from luck (the
random initial weights, crop positions and augmentation all depend on the seed). So we
repeat the baseline with a second seed to see how much results move by chance alone, and
run the new setting with the same two seeds.

| Run | Scheduler | Seed | Purpose |
|-----|-----------|------|---------|
| E0  | plateau   | 0    | existing baseline |
| E1  | plateau   | 1    | how much does the baseline move with a new seed? |
| E2  | cosine, 2 warm-up epochs, to 1e-6 | 0 | the change, same seed as E0 |
| E3  | cosine, 2 warm-up epochs, to 1e-6 | 1 | the change, same seed as E1 |

**Prediction (written before running).** Cosine ends 0.2-0.5 dB higher in val SI-SDRi,
with most of the gain in the last 10-15 epochs when the rate gets small. The seed-to-seed
spread of the baseline is about 0.1-0.2 dB. If the gap between schedulers is not clearly
larger than the gap between seeds, we call it "no measurable difference".

For the cosine runs early stopping was effectively turned off (`--patience 100`), because
the schedule is planned to end at epoch 50 and stopping early would cut off the low-rate
phase it exists for. Each run took about 25 minutes (28-30 s per epoch from the SSD).

**Results (November 30, 2026), validation set.**

| Run | Scheduler | Seed | Best val loss (epoch) | Val SI-SDRi at best | Mean val SI-SDRi, last 5 epochs | Final train loss |
|-----|-----------|------|------------------|----------|----------|--------|
| E0  | plateau   | 0    | 0.0595 (50)      | +8.73 dB | +8.56 dB | 0.0573 |
| E1  | plateau   | 1    | 0.0590 (49)      | +8.83 dB | +8.74 dB | 0.0558 |
| E2  | cosine    | 0    | 0.0594 (50)      | +8.85 dB | +8.84 dB | 0.0563 |
| E3  | cosine    | 1    | 0.0594 (46)      | +8.81 dB | +8.81 dB | 0.0563 |

- Seed alone moved the baseline by 0.10 dB (E0 vs E1). Cosine vs plateau, averaged over
  the two seeds: +8.83 vs +8.78 dB, a 0.05 dB gap. **That is smaller than the seed noise,
  so there is no measurable difference.** The prediction (0.2-0.5 dB) was wrong.
- In E1 the plateau scheduler *did* halve the rate twice near the end (down to 7.5e-5), so
  E1 partly behaved like a decaying schedule. Once the rate comes down, both schedulers
  land in the same place.
- What cosine does buy is a stable ending: its last five epochs are all within 0.05 dB of
  the best, while the plateau runs wander (E0's epoch 48 dropped to +8.00 dB). With cosine
  the last checkpoint is as good as the best one, and there is no patience to tune.
- Train loss (about 0.056) is only slightly below validation loss (about 0.059), and both
  were still falling. The model is not memorising the training set; it is limited by its
  size, the amount of data or the training time, not by the learning-rate schedule.

**Test set (run once, after the decision above), full utterances, 824 files.**

| Model | SI-SDR (dB) | STOI | PESQ (wide-band) |
|-------|------------:|-----:|-----------------:|
| Noisy input       |  8.44 | 0.921 | 1.97 |
| E0 (plateau, s0)  | 18.79 | 0.943 | 2.84 |
| E2 (cosine, s0)   | 18.74 | 0.945 | 2.76 |

The noisy-input PESQ of 1.97 matches the figure published for this test set, which is a
good check that the evaluation code is computing PESQ the standard way. The 0.08 PESQ gap
between E0 and E2 comes from one run each, and choosing a model because it scored better
on the test set would turn the test set into a second validation set, so we don't act on it.

For orientation, published wide-band PESQ on this test set (from memory of the papers,
rounded; check the papers before quoting): SEGAN about 2.2, Wave-U-Net about 2.4,
DEMUCS about 3.1, recent models about 3.3-3.5. This model sits between Wave-U-Net and
DEMUCS.

**Decision.** Use the cosine schedule from now on (equal quality, stable ending, no
patience setting). Keep E0 as the reported model in the README; nothing measured here
justifies replacing it.

## Next question: is the model too small, or does it need more data?

The train/validation gap says the model is under-fitting, so the next experiments change
capacity and data, one at a time, with the cosine schedule and two seeds each:

1. `--base-channels 48` (10.4 M parameters, 1.4x; channels are capped at 512 in the deepest
   layers, so width grows the model less than you might expect). Same data.
2. Train on `trainset_56spk_wav` (twice the speakers) at the current size. Needs the
   56-speaker set resampled to 16 kHz and copied to the SSD first.
3. Longer training (100 epochs) only if 1 or 2 is still improving at the end.
