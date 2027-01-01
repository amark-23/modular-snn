import copy
import time

import numpy as np

from tasks import Batch
from training.evaluation import Scorer
from training.trainer import Trainer


def train_to_target(
    trainer: Trainer,
    trials: Batch,
    score: Scorer,
    target: float,
    updates: int,
    report_every: int = 100,
    keep_best: bool = True,
) -> tuple[list[float], float]:
    """Train on the trainer's current task until the accuracy on trials reaches the target.

    The model is left with its best weights, and the best accuracy is returned with the losses.
    Without keep_best, both are the last ones. This is safer where trials are few or alike,
    since the best score can then be a lucky one.
    """
    losses, best, best_weights, start = [], -1.0, None, time.time()
    for update in range(1, updates + 1):
        losses.append(trainer.update())
        if update % report_every and update != updates:
            continue
        accuracy, spikes = score(trainer.model, trials)
        if accuracy > best:
            best = accuracy
            if keep_best:
                best_weights = copy.deepcopy(trainer.model.state_dict())
        print(
            f"  update {update:4}  loss {np.mean(losses[-report_every:]):.4f}  "
            f"correct {100 * accuracy:5.1f}%  (best {100 * best:.1f}%)  "
            f"spikes {spikes:4.1f}  {time.time() - start:.0f} s",
            flush=True,
        )
        if best >= target:
            break
    if not keep_best:
        return losses, accuracy
    trainer.model.load_state_dict(best_weights)
    return losses, best
