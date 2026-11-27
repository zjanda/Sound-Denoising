"""Manifests: lists of ``{'noisy_path', 'clean_path'}`` pairs for VoiceBank-DEMAND."""
from __future__ import annotations

import json
import os
import warnings
from pathlib import Path, PurePosixPath

WORKSPACE_FILE = "Sound_Denoising.code-workspace"
DATA_DIR_ENV = "VOICEBANK_DEMAND_DIR"


def _strip_prefix(sub_dir_context: str) -> str:
    for prefix in ("clean_", "noisy_"):
        if sub_dir_context.startswith(prefix):
            return sub_dir_context[len(prefix):]
    return sub_dir_context


def create_manifest(manifest_name: str | None, data_dir, sub_dir_context: str,
                    save: bool = True) -> list[dict]:
    """Pair ``clean_<ctx>`` and ``noisy_<ctx>`` files under ``data_dir`` by relative path.

    Args:
        manifest_name: JSON file to write (``None`` = do not write).
        data_dir: dataset root containing ``clean_<ctx>/`` and ``noisy_<ctx>/``.
        sub_dir_context: e.g. ``'trainset_28spk_wav'`` (a ``clean_``/``noisy_`` prefix is
            accepted and stripped).
        save: write the manifest to ``manifest_name``.

    Returns:
        Sorted list of ``{'noisy_path': str, 'clean_path': str}``.

    Raises:
        FileNotFoundError: if either folder is missing.
    """
    ctx = _strip_prefix(sub_dir_context)
    data_dir = Path(data_dir)
    clean_dir, noisy_dir = data_dir / f"clean_{ctx}", data_dir / f"noisy_{ctx}"
    for d in (clean_dir, noisy_dir):
        if not d.is_dir():
            raise FileNotFoundError(f"Folder {d} does not exist")

    clean_files = {p.relative_to(clean_dir).as_posix() for p in clean_dir.rglob("*.wav")}
    noisy_files = {p.relative_to(noisy_dir).as_posix() for p in noisy_dir.rglob("*.wav")}
    unmatched = clean_files ^ noisy_files
    if unmatched:
        warnings.warn(f"{len(unmatched)} files in {ctx} have no clean/noisy partner and were "
                      f"skipped (e.g. {sorted(unmatched)[0]})")

    manifest = [{"noisy_path": (noisy_dir / rel).as_posix(),
                 "clean_path": (clean_dir / rel).as_posix()}
                for rel in sorted(clean_files & noisy_files)]

    if save and manifest_name is not None:
        Path(manifest_name).parent.mkdir(parents=True, exist_ok=True)
        with open(manifest_name, "w") as f:
            json.dump(manifest, f, indent=1)
    return manifest


def reroot_manifest(manifest: list[dict], data_dir) -> list[dict]:
    """Point every path at a new dataset root.

    The part of each path from the ``clean_*``/``noisy_*`` folder onwards is kept; everything
    before it is replaced by ``data_dir``. Windows backslashes are handled.
    """
    root = Path(data_dir)
    out = []
    for item in manifest:
        new = {}
        for key, value in item.items():
            if not key.endswith("_path"):
                new[key] = value
                continue
            parts = PurePosixPath(str(value).replace("\\", "/")).parts
            idx = next((i for i, p in enumerate(parts)
                        if p.startswith("clean_") or p.startswith("noisy_")), None)
            if idx is None:
                raise ValueError(f"cannot find a clean_/noisy_ folder in {value}")
            new[key] = root.joinpath(*parts[idx:]).as_posix()
        out.append(new)
    return out


def load_manifest(manifest_name, data_dir=None) -> list[dict]:
    """Load a manifest JSON; if ``data_dir`` is given, re-root its paths there."""
    with open(manifest_name, "r") as f:
        manifest = json.load(f)
    if data_dir is not None:
        manifest = reroot_manifest(manifest, data_dir)
    return manifest


def speaker_of(path) -> str:
    """Speaker id from a VoiceBank file name, e.g. ``.../p226_001.wav`` -> ``'p226'``."""
    name = PurePosixPath(str(path).replace("\\", "/")).name
    return name.split("_")[0]


def split_by_speaker(manifest: list[dict], val_speakers) -> tuple[list[dict], list[dict]]:
    """Split into ``(train, val)``; items whose speaker is in ``val_speakers`` go to val."""
    val_speakers = set(val_speakers or [])
    train, val = [], []
    for item in manifest:
        (val if speaker_of(item["clean_path"]) in val_speakers else train).append(item)
    return train, val


def _find_workspace_file() -> Path | None:
    starts = [Path.cwd().resolve(), Path(__file__).resolve().parent]
    for start in starts:
        for d in (start, *start.parents):
            candidate = d / WORKSPACE_FILE
            if candidate.is_file():
                return candidate
    return None


def get_data_dir() -> str:
    """Dataset root: ``$VOICEBANK_DEMAND_DIR``, else the second folder in the workspace file.

    The working directory is not changed.

    Raises:
        FileNotFoundError: if neither source gives a directory.
    """
    env = os.environ.get(DATA_DIR_ENV)
    if env:
        return env
    ws = _find_workspace_file()
    if ws is not None:
        with open(ws, "r") as f:
            data = json.load(f)
        folders = data.get("folders", [])
        if len(folders) > 1 and "path" in folders[1]:
            path = Path(folders[1]["path"])
            if not path.is_absolute():
                path = ws.parent / path
            return path.as_posix()
    raise FileNotFoundError(
        f"No dataset directory: set {DATA_DIR_ENV} or add the dataset as the second folder "
        f"in {WORKSPACE_FILE}, or pass --data-dir.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Write a VoiceBank-DEMAND manifest.")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--subset", default="trainset_28spk_wav")
    parser.add_argument("--out", default=None, help="JSON path (default: manifest_<subset>.json)")
    args = parser.parse_args()
    data_dir = args.data_dir or get_data_dir()
    out = args.out or f"manifest_{_strip_prefix(args.subset)}.json"
    m = create_manifest(out, data_dir, args.subset, save=True)
    print(f"{len(m)} pairs written to {out}")
