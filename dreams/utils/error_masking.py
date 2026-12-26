import numpy as np

from dreams.utils.rarity_masking import mz_to_bin


class ErrorMasking:
    """Track masked-peak errors by unshifted m/z bin for a single training process."""

    bin_size = 1.0
    prior_count = 50
    window_decay = 0.9

    def __init__(self, max_mz, warmup_steps=5000, refresh_steps=500):
        if warmup_steps < 1 or refresh_steps < 1:
            raise ValueError('Error masking warmup and refresh steps must be positive.')
        self.warmup_steps = warmup_steps
        self.refresh_steps = refresh_steps
        self.n_bins = int(np.ceil(max_mz / self.bin_size)) + 1
        self.last_refresh_step = 0
        self.weights = np.ones(self.n_bins, dtype=np.float32)
        self.counts = np.zeros(self.n_bins)
        self.errors = np.zeros(self.n_bins)
        self.window_counts = np.zeros(self.n_bins)
        self.window_errors = np.zeros(self.n_bins)

    def bin_indices(self, mz):
        return mz_to_bin(mz, self.bin_size, self.n_bins)

    def observe(self, bins, wrong):
        self.window_counts += np.bincount(bins, minlength=self.n_bins)
        self.window_errors += np.bincount(bins, weights=wrong, minlength=self.n_bins)

    def finish_step(self, step):
        next_refresh = self.last_refresh_step + self.refresh_steps if self.last_refresh_step else self.warmup_steps
        if step < next_refresh:
            return

        self.counts *= self.window_decay
        self.counts += self.window_counts
        self.errors *= self.window_decay
        self.errors += self.window_errors
        self.window_counts.fill(0)
        self.window_errors.fill(0)
        self.last_refresh_step = step

        if self.errors.sum() == 0:
            self.weights.fill(1)
            return
        global_rate = self.errors.sum() / self.counts.sum()
        smoothed_rate = (self.errors + self.prior_count * global_rate) / (self.counts + self.prior_count)
        self.weights[:] = np.clip(smoothed_rate / global_rate, 0.5, 2.0)

    def state_dict(self):
        return {
            'warmup_steps': self.warmup_steps,
            'refresh_steps': self.refresh_steps,
            'last_refresh_step': self.last_refresh_step,
            'weights': self.weights.tolist(),
            'counts': self.counts.tolist(),
            'errors': self.errors.tolist(),
            'window_counts': self.window_counts.tolist(),
            'window_errors': self.window_errors.tolist(),
        }

    def load_state_dict(self, state):
        if state['warmup_steps'] != self.warmup_steps or state['refresh_steps'] != self.refresh_steps:
            raise ValueError('Resume error masking with the same warmup and refresh schedule.')
        arrays = {name: np.asarray(state[name]) for name in ('weights', 'counts', 'errors', 'window_counts', 'window_errors')}
        if any(values.shape != (self.n_bins,) for values in arrays.values()):
            raise ValueError('Error masking checkpoint has a different m/z bin grid.')
        for name, values in arrays.items():
            getattr(self, name)[:] = values
        self.last_refresh_step = state['last_refresh_step']
