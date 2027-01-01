import torch

from tasks.base import Batch, Task
from tasks.bursts import draw_spikes, in_burst


class SameDifferentTask(Task):
    """Two patterns arrive with a wait in between. Are they different?

    The second pattern comes together with a compare signal. Label 1 means
    different and label 0 means same, in equal shares. Only the steps from the
    compare signal onwards count.

    The signal comes at the same step for every trial of a batch and at a different
    step in every batch. The wait varies from trial to trial.
    """

    def __init__(
        self,
        patterns: torch.Tensor,
        wait_range: tuple[int, int],
        lead_steps: int,
        partners: torch.Tensor | None = None,
        changed_groups: int | None = None,
        lead_jitter: int = 40,
        response_steps: int = 30,
        channels_per_group: int = 8,
        burst_steps: int = 5,
        burst_probability: float = 0.5,
        background_probability: float = 0.02,
    ) -> None:
        """patterns holds the first patterns, (patterns, groups) with entries 0 or 1.

        When the second pattern differs, it is drawn from partners (by default from
        patterns). changed_groups sets in how many groups it differs; None allows any.
        """
        num_groups = patterns.shape[1]
        super().__init__(in_size=(num_groups + 1) * channels_per_group, out_size=1)
        if not 0 <= wait_range[0] <= wait_range[1]:
            raise ValueError("wait_range must be (shortest, longest) with 0 <= shortest <= longest")
        partners = patterns if partners is None else partners
        distance = (patterns.unsqueeze(1) != partners.unsqueeze(0)).sum(dim=2)
        allowed = distance > 0 if changed_groups is None else distance == changed_groups
        if not allowed.any(dim=1).all():
            raise ValueError("some patterns have no partner that differs as requested")
        self.patterns = patterns
        self.partners = partners
        self.partner_weights = allowed.float()
        self.wait_range = wait_range
        self.lead_steps = lead_steps
        self.lead_jitter = lead_jitter
        self.response_steps = response_steps
        self.channels_per_group = channels_per_group
        self.burst_steps = burst_steps
        self.burst_probability = burst_probability
        self.background_probability = background_probability

    def sample(self, num_trials: int, generator: torch.Generator) -> Batch:
        choice = torch.randint(len(self.patterns), (num_trials,), generator=generator)
        different = torch.rand(num_trials, 1, generator=generator) < 0.5
        partner = torch.multinomial(self.partner_weights[choice], 1, generator=generator)
        first = self.patterns[choice]
        second = torch.where(different, self.partners[partner.squeeze(1)], first)

        shortest, longest = self.wait_range
        jitter = int(torch.randint(self.lead_jitter + 1, (1,), generator=generator))
        compare_step = self.lead_steps + jitter + self.burst_steps + longest
        waits = torch.randint(shortest, longest + 1, (num_trials,), generator=generator)
        first_start = compare_step - waits - self.burst_steps

        steps = torch.arange(compare_step + self.response_steps).unsqueeze(1)
        first_shown = in_burst(steps - first_start, self.burst_steps).unsqueeze(2)
        comparing = in_burst(steps - compare_step, self.burst_steps)
        comparing = comparing.expand(-1, num_trials).unsqueeze(2)
        groups = (first_shown & first.bool()) | (comparing & second.bool())
        inputs = draw_spikes(
            torch.cat([groups, comparing], dim=2),
            self.channels_per_group,
            self.burst_probability,
            self.background_probability,
            generator,
        )
        return Batch(inputs, different.float(), response_start=compare_step)
