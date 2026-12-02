"""Unit tests for radan_engine.adaptive_spec."""

import torch

from radan_engine.adaptive_spec import AdaptiveSpecRunner, SpecGraphHandle


def _make_mock_ladder(accept_schedule):
    """Create mock handles for ks=(0, 2, 4) over a deterministic target token sequence."""
    state = {
        "n_out": torch.tensor([1], dtype=torch.long),
        "accepted": torch.tensor([0], dtype=torch.long),
        "rounds": torch.tensor([0], dtype=torch.long),
        "out": torch.zeros(256, dtype=torch.long),
    }
    state["out"][0] = 100

    def make_handle(k: int) -> SpecGraphHandle:
        def replay():
            pos = int(state["n_out"])
            if k == 0:
                state["out"][pos] = 100 + pos
                state["n_out"].add_(1)
                state["rounds"].add_(1)
                return
            acc = accept_schedule(pos, k)
            for j in range(acc + 1):
                state["out"][pos + j] = 100 + pos + j
            state["n_out"].add_(acc + 1)
            state["accepted"].add_(acc)
            state["rounds"].add_(1)

        return SpecGraphHandle(
            k=k,
            replay=replay,
            n_out=state["n_out"],
            accepted=state["accepted"],
            rounds=state["rounds"],
            out=state["out"],
        )

    return state, {k: make_handle(k) for k in (0, 2, 4)}


def test_adaptive_high_acceptance_picks_k4_and_exact():
    state, handles = _make_mock_ladder(lambda pos, k: k)
    runner = AdaptiveSpecRunner(handles, ema_alpha=0.4, init_accept=0.85)
    runner.cost_ms = {0: 1.0, 2: 1.6, 4: 2.2}
    stats = runner.run(target_n_out=65)
    assert stats.rounds_by_k[4] > 10
    assert stats.rounds_by_k[0] == 0
    assert torch.equal(state["out"][:65], torch.arange(100, 165))


def test_adaptive_low_acceptance_falls_back_to_k0_and_recovers():
    # Tokens 1..40 are unpredictable (acc=0), tokens 41..120 are predictable (acc=k)
    def schedule(pos, k):
        return 0 if pos <= 40 else k

    state, handles = _make_mock_ladder(schedule)
    runner = AdaptiveSpecRunner(handles, ema_alpha=0.5, init_accept=0.85, probe_every=8)
    runner.cost_ms = {0: 1.0, 2: 1.8, 4: 2.6}
    stats = runner.run(target_n_out=100)
    # Must fall back to k=0 during the unpredictable region, then probe and recover k=4 later
    assert stats.rounds_by_k[0] >= 15
    assert stats.probes >= 1
    assert stats.rounds_by_k[4] >= 5
    assert torch.equal(state["out"][:100], torch.arange(100, 200))


def test_adaptive_confidence_p_min_forces_k0():
    state, handles = _make_mock_ladder(lambda pos, k: k)
    runner = AdaptiveSpecRunner(handles, p_min=0.5)
    runner.cost_ms = {0: 1.0, 2: 1.5, 4: 2.0}
    assert runner.choose_k(plain_streak=0, last_conf=0.2)[0] == 0
    assert runner.choose_k(plain_streak=0, last_conf=0.8)[0] == 4
