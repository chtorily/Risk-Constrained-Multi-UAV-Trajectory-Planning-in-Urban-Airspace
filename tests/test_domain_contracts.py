"""Pin domain interfaces and the independent v1 distance calculations."""

import pickle

from p3da.core.geometry import closest_approach, closest_approach_distance
from p3da.core.grid import NavigationGrid
from p3da.core.kinematics import KinematicLimits, enumerate_motion_primitives
from p3da.core.lattice import VoxelLattice
from p3da.geometry import minimum_synchronous_separation
from p3da.io import wire
from p3da.mapf.deadline import Deadline
from p3da.mapf.types import MAPFStatus
from p3da.planning.planner import PlanningFailure
from p3da.risk.occupancy_field import OccupancyField
from p3da.occupancy import SharedOccupancyField


def test_distance_rounding() -> None:
    """The witness and relative displacement formulas differ by one ulp."""
    points = ((-2, -4, 2), (-2, 0, -9), (-4, -10, 3), (-9, 2, 5))
    assert closest_approach is minimum_synchronous_separation
    assert closest_approach(*points).minimum_distance_m.hex() == "0x1.8d82573efc2d3p+2"
    assert closest_approach_distance(*points).hex() == "0x1.8d82573efc2d4p+2"


def test_grid_cache_is_local() -> None:
    lattice = VoxelLattice()
    grid = NavigationGrid((3, 3, 3), lattice)
    other = pickle.loads(pickle.dumps(grid))
    assert grid == other
    assert grid._cached_segment is not other._cached_segment
    assert lattice.voxel_index_at((-0.1, 0.0, 0.0)) == (-1, 0, 0)
    assert other.is_segment_free((0.5, 0.5, 0.5), (1.5, 1.5, 1.5))


def test_primitive_order() -> None:
    limits = KinematicLimits(2, 3, 1, tolerance_si=1e-8)
    assert limits == KinematicLimits(2, 3, 1, tolerance=1e-8)
    offsets = [a.offset for a in enumerate_motion_primitives(VoxelLattice(), 1, limits)]
    assert offsets == sorted(offsets)


def test_wire_and_legacy_names() -> None:
    assert tuple(s.value for s in MAPFStatus) == wire.STATUS_VALUES
    assert tuple(s.value for s in PlanningFailure) == wire.PLANNING_FAILURE_CODES
    assert SharedOccupancyField is OccupancyField
    deadline = Deadline(1.0, clock=lambda: 2.0, deadline_perf_s=2.0)
    assert deadline.is_expired() and deadline.expired()
