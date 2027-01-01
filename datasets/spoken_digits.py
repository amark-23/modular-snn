"""The Spiking Heidelberg Digits: spoken digits as spikes of a model of the inner ear.

Zero to nine in English and German, by 12 speakers, on 700 channels in order of
frequency. Two of the speakers occur only in the test part. Described by Cramer et al.,
IEEE Transactions on Neural Networks and Learning Systems 33, 2744 (2022).
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from datasets.download import download, unpack

FOLDER = Path(__file__).resolve().parents[1] / "data" / "spoken_digits"
ADDRESS = "https://zenkelab.org/datasets/shd"
CHECKSUMS = {
    "train": "d47c9825dee33347913e8ce0f2be08b0",
    "test": "3062a80ec0c5719404d5b02e166543b1",
}
CHANNELS = 700
BANDS = 70  # neighbouring channels are added up
STEP_SECONDS = 0.01
NUM_STEPS = 140  # 1.4 seconds


@dataclass(frozen=True)
class SpokenDigits:
    """One part of the dataset. Recording i is spikes[i]."""

    spikes: np.ndarray  # number of spikes, (recordings, steps, bands), uint8
    labels: np.ndarray  # number of the word
    speakers: np.ndarray  # number of the speaker
    words: list[str]  # name of each word

    def __len__(self) -> int:
        return len(self.labels)


def count_spikes(times: np.ndarray, units: np.ndarray) -> np.ndarray:
    """Spikes per step and band, (steps, bands), from the time and channel of each spike."""
    steps = (times.astype(np.float64) / STEP_SECONDS).astype(int)
    inside = steps < NUM_STEPS
    bands = units.astype(int) * BANDS // CHANNELS
    counts = np.zeros((NUM_STEPS, BANDS), dtype=int)
    np.add.at(counts, (steps[inside], bands[inside]), 1)
    return np.minimum(counts, 255).astype(np.uint8)


def convert(part: str) -> None:
    """Read the original file of one part and save it as counts."""
    import h5py

    with h5py.File(FOLDER / f"shd_{part}.h5", "r") as file:
        times, units = file["spikes"]["times"], file["spikes"]["units"]
        labels = file["labels"][()].astype(int)
        spikes = np.zeros((len(labels), NUM_STEPS, BANDS), dtype=np.uint8)
        for index in range(len(labels)):
            spikes[index] = count_spikes(times[index], units[index])
            if index % 500 == 0 or index + 1 == len(labels):
                print(f"\rConverting {part}: {index + 1} of {len(labels)}", end="", flush=True)
        print()
        words = [w.decode() if isinstance(w, bytes) else str(w) for w in file["extra"]["keys"][()]]
        speakers = file["extra"]["speaker"][()].astype(int)
    np.savez(FOLDER / f"{part}.npz", spikes=spikes, labels=labels, speakers=speakers, words=words)


def load_spoken_digits(part: str) -> SpokenDigits:
    """part is "train" or "test"."""
    path = FOLDER / f"{part}.npz"
    if not path.exists():
        raise SystemExit("The dataset is missing.\nRun first: python -m datasets")
    data = np.load(path)
    return SpokenDigits(
        spikes=data["spikes"],
        labels=data["labels"],
        speakers=data["speakers"],
        words=data["words"].tolist(),
    )


def prepare() -> None:
    """Download both parts and convert them. Parts that are ready are skipped."""
    for part, md5 in CHECKSUMS.items():
        archive, original = FOLDER / f"shd_{part}.h5.gz", FOLDER / f"shd_{part}.h5"
        if (FOLDER / f"{part}.npz").exists():
            continue
        download(f"{ADDRESS}/{archive.name}", archive, md5)
        unpack(archive, original)
        convert(part)
        original.unlink()
    for part in CHECKSUMS:
        data = load_spoken_digits(part)
        print(f"{part}: {len(data)} recordings, {len(set(data.speakers.tolist()))} speakers")
    print(f"Words: {', '.join(data.words)}")
