from __future__ import annotations

from tokengate.limiter.redis import _gcra_params


def test_gcra_params_use_microseconds() -> None:
    interval, tolerance = _gcra_params(200_000)
    assert interval == 300
    assert tolerance == (200_000 - 1) * 300


def test_gcra_params_common_rates() -> None:
    assert _gcra_params(60_000)[0] == 1_000
    assert _gcra_params(40_000)[0] == 1_500
    assert _gcra_params(100)[0] == 600_000
    assert _gcra_params(60)[0] == 1_000_000


def test_gcra_params_never_fall_below_one_microsecond() -> None:
    assert _gcra_params(1_000_000_000)[0] == 1


def test_gcra_effective_throughput_matches_limit() -> None:
    for burst in (1_000, 40_000, 60_000, 200_000):
        interval, _ = _gcra_params(burst)
        tokens_per_second = 1_000_000 / interval
        assert tokens_per_second * 60 >= burst * 0.999
        assert tokens_per_second * 60 <= burst * 1.001
