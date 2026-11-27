"""Live denoising: microphone -> model -> speakers.

    python -m src.demonstrative.live_denoise --checkpoint runs/v3/best.pt

Requires the optional ``sounddevice`` package (``pip install sounddevice``). Use headphones
to avoid feedback. Audio is captured at the checkpoint's sample rate (mono).
``--bypass`` passes the microphone straight through for comparison.
"""
from __future__ import annotations

import argparse


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--checkpoint', required=False)
    p.add_argument('--block-ms', type=float, default=100.0, help='block size (latency) in ms')
    p.add_argument('--context-seconds', type=float, default=1.0)
    p.add_argument('--device', default=None, help='torch device')
    p.add_argument('--input-device', default=None, help='sounddevice input device (name or index)')
    p.add_argument('--output-device', default=None, help='sounddevice output device (name or index)')
    p.add_argument('--bypass', action='store_true')
    p.add_argument('--list-devices', action='store_true')
    args = p.parse_args(argv)

    try:
        import sounddevice as sd
    except ImportError as e:
        raise SystemExit('live_denoise needs sounddevice: pip install sounddevice') from e
    if args.list_devices:
        print(sd.query_devices())
        return
    if not args.checkpoint:
        p.error('--checkpoint is required')

    from src.inference.denoise import Denoiser, StreamingDenoiser

    denoiser = Denoiser.from_checkpoint(args.checkpoint, device=args.device)
    stream_dn = StreamingDenoiser(denoiser, context_seconds=args.context_seconds)
    sr = denoiser.sample_rate
    block = int(sr * args.block_ms / 1000)

    def as_device(v):
        return int(v) if v is not None and str(v).isdigit() else v

    def callback(indata, outdata, frames, time, status):
        if status:
            print(status)
        x = indata[:, 0]
        y = x if args.bypass else stream_dn.process(x)
        outdata[:, 0] = y.clip(-1, 1)

    print(f'live denoising at {sr} Hz, block {block} samples ({args.block_ms:.0f} ms). Ctrl+C to stop.')
    with sd.Stream(samplerate=sr, blocksize=block, channels=1, dtype='float32', callback=callback,
                   device=(as_device(args.input_device), as_device(args.output_device))):
        try:
            while True:
                sd.sleep(1000)
        except KeyboardInterrupt:
            print('stopped')


if __name__ == '__main__':
    main()
