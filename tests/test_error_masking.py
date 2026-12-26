import numpy as np
import pytest

from dreams.utils.error_masking import ErrorMasking


def observe(state, counts, errors):
    bins = np.repeat(np.arange(len(counts)), counts)
    wrong = np.concatenate([np.arange(count) < error for count, error in zip(counts, errors)])
    state.observe(bins, wrong)


def test_error_weights_start_after_warmup_and_prefer_missed_bins():
    state = ErrorMasking(max_mz=3, warmup_steps=5, refresh_steps=2)
    observe(state, [1000, 500, 500], [0, 50, 500])
    state.finish_step(4)
    np.testing.assert_array_equal(state.weights, 1)

    state.finish_step(5)
    assert state.weights.tolist() == [0.5, 0.5, 2.0, 1.0]

    first_weights = state.weights.copy()
    observe(state, [1000, 500, 500], [1000, 0, 0])
    state.finish_step(6)
    np.testing.assert_array_equal(state.weights, first_weights)
    state.finish_step(7)
    assert state.weights[0] > first_weights[0]
    assert state.weights[2] < first_weights[2]


def test_resume_restores_the_weights_and_pending_observations():
    ongoing = ErrorMasking(max_mz=2, warmup_steps=2, refresh_steps=2)
    observe(ongoing, [20, 100], [10, 5])
    ongoing.finish_step(2)
    observe(ongoing, [10, 100], [5, 35])
    ongoing.finish_step(3)
    checkpoint = ongoing.state_dict()

    resumed = ErrorMasking(max_mz=2, warmup_steps=2, refresh_steps=2)
    resumed.load_state_dict(checkpoint)
    assert resumed.state_dict() == checkpoint
    for state in (ongoing, resumed):
        observe(state, [45, 100], [20, 10])
        state.finish_step(4)
    assert resumed.state_dict() == ongoing.state_dict()


def test_resume_requires_the_same_refresh_schedule():
    state = ErrorMasking(max_mz=2, refresh_steps=500)
    with pytest.raises(ValueError, match='same warmup and refresh schedule'):
        ErrorMasking(max_mz=2, refresh_steps=250).load_state_dict(state.state_dict())
