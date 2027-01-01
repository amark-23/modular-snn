import torch
from torch import Tensor

from tasks.audio.voice_changes import VoiceChanges
from tasks.base import Batch, Task


class SpokenWordTask(Task):
    """Recordings of words. The label is the number of the word.

    Every batch holds several recordings of each of its words, so that recordings of the
    same word and of different words can be compared. The answer is read at the last step.
    """

    def __init__(
        self,
        sounds: Tensor,
        words: Tensor,
        digits: int,
        words_per_batch: int,
        changes: VoiceChanges | None = None,
    ) -> None:
        """sounds is (recordings, steps, bands), and words is (recordings,)."""
        super().__init__(in_size=sounds.shape[2], out_size=digits)
        if len(sounds) != len(words):
            raise ValueError("there must be one word per recording")
        self.sounds = sounds
        self.words = words
        self.changes = changes
        self.recordings = [torch.nonzero(words == w).flatten() for w in words.unique()]
        if not 2 <= words_per_batch <= len(self.recordings):
            raise ValueError(f"words_per_batch must be from 2 to {len(self.recordings)}")
        self.words_per_batch = words_per_batch

    def sample(self, num_trials: int, generator: torch.Generator) -> Batch:
        per_word, rest = divmod(num_trials, self.words_per_batch)
        if rest or per_word < 2:
            raise ValueError("a batch needs the same number of recordings, at least 2, per word")
        chosen = []
        for word in torch.randperm(len(self.recordings), generator=generator).tolist():
            if len(chosen) == self.words_per_batch:
                break
            pool = self.recordings[word]
            chosen.append(pool[torch.randint(len(pool), (per_word,), generator=generator)])
        index = torch.cat(chosen)
        sounds = self.sounds[index]
        if self.changes is not None:
            sounds = self.changes.apply(sounds, generator)
        return self._batch(sounds.float(), self.words[index])

    def every_recording(self) -> Batch:
        """All recordings once and unchanged, for tests."""
        return self._batch(self.sounds, self.words)

    @staticmethod
    def _batch(sounds: Tensor, words: Tensor) -> Batch:
        inputs = sounds.transpose(0, 1)
        return Batch(inputs=inputs, labels=words, response_start=len(inputs) - 1)
