import numpy as np

from datasets.spoken_digits import BANDS, NUM_STEPS, count_spikes


def test_spikes_are_counted_by_step_and_band():
    times = np.array([0.001, 0.002, 0.025, 0.025], dtype=np.float16)
    units = np.array([0, 9, 10, 699], dtype=np.int16)

    counts = count_spikes(times, units)

    assert counts.shape == (NUM_STEPS, BANDS)
    assert counts[0, 0] == 2
    assert counts[2, 1] == 1
    assert counts[2, 69] == 1
    assert counts.sum() == 4


def test_late_spikes_are_left_out():
    counts = count_spikes(np.array([0.5, 99.0]), np.array([5, 5]))

    assert counts.sum() == 1
