"""Pin the first draw of each manuscript random stream."""

from p3da.benchmarks.queue_policy import QUEUE_SEED, queue_rng
from p3da.benchmarks.separation_sampling import separation_rng
from p3da.benchmarks.holdout_scenarios import CONSTRUCTION_ID, DEFAULT_CONFIG, _derive_seed
from p3da.benchmarks.task_worker import sigma_rng


def test_queue() -> None:
    """Lock the XOR policy seed."""
    assert QUEUE_SEED == 2026101306
    assert queue_rng(42, QUEUE_SEED).random() == 0.7805229861462649


def test_sigma() -> None:
    """Lock the uncertainty shuffle offset."""
    assert sigma_rng(42).random() == 0.3412638334283433


def test_separation() -> None:
    """Exercise both seed words and the process code."""
    rng = separation_rng((1 << 32) + 42, "independent_gaussian")
    assert rng.random() == 0.5840641817114265


def test_holdout() -> None:
    """Lock the first deterministic holdout seed."""
    assert CONSTRUCTION_ID == "round2-neutral-balanced-3d-geometric-v1"
    assert _derive_seed(DEFAULT_CONFIG.base_seed, CONSTRUCTION_ID, 0) == 11300455659508733429
