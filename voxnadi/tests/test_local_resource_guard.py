"""Resource-limit decisions must stop before workload reserves are exhausted."""
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from local_resource_guard import GIB, reasons


def normal():
    return {'pressure_level': 1, 'memory_free_percentage_indicator': 80,
            'disk_free_bytes': 8 * GIB, 'swap_used_bytes': GIB, 'training_jobs': []}


def test_normal_preflight_and_own_process_are_allowed():
    sample = normal()
    sample['training_jobs'] = [{'pid': os.getpid()}]
    assert reasons(sample, startup=True) == []


def test_another_heavy_job_prevents_launch():
    sample = normal()
    sample['training_jobs'] = [{'pid': os.getpid() + 1000000}]
    assert 'another_heavy_job_is_running' in reasons(sample, startup=True)


def test_warning_requires_recovery_before_start_and_stops_if_sustained():
    sample = {**normal(), 'pressure_level': 2}
    assert 'memory_pressure_warning' in reasons(sample, startup=True)
    assert reasons(sample, warning_samples=1) == []
    assert 'memory_pressure_warning' in reasons(sample, warning_samples=2)


def test_critical_pressure_stops_immediately():
    assert 'critical_memory_pressure' in reasons({**normal(), 'pressure_level': 4})


def test_disk_reserve_applies_before_and_during_work():
    assert 'disk_reserve_reached' in reasons({**normal(), 'disk_free_bytes': 5.5 * GIB}, startup=True)
    assert 'disk_reserve_reached' in reasons({**normal(), 'disk_free_bytes': 4.9 * GIB})


def test_swap_growth_and_total_swap_are_bounded():
    assert 'swap_growth_limit_reached' in reasons({**normal(), 'swap_used_bytes': 1.6 * GIB}, initial_swap=GIB)
    assert 'swap_limit_reached' in reasons({**normal(), 'swap_used_bytes': 3.1 * GIB})


def test_unknown_pressure_and_low_availability_fail_closed():
    assert 'unknown_memory_pressure' in reasons({**normal(), 'pressure_level': -1})
    assert 'low_memory_availability_indicator' in reasons({**normal(), 'memory_free_percentage_indicator': 10})
