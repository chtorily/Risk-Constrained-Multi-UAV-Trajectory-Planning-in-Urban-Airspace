"""Tests for continuous obstacle traversal and corner-clipping checks on NavigationGrid."""

from __future__ import annotations

import unittest

from p3da.grid import NavigationGrid
from p3da.models import VoxelLattice


class NavigationGridTests(unittest.TestCase):
    """Verify obstacle-free segment checks across neighboring and blocked voxels."""

    def test_segment_through_obstacle_is_rejected(self) -> None:
        lattice = VoxelLattice(voxel_size_m=(10.0, 10.0, 10.0))
        grid = NavigationGrid(shape=(3, 1, 1), lattice=lattice, obstacles=frozenset({(1, 0, 0)}))
        self.assertFalse(
            grid.segment_is_obstacle_free(lattice.center((0, 0, 0)), lattice.center((2, 0, 0)))
        )

    def test_clear_segment_is_accepted(self) -> None:
        lattice = VoxelLattice(voxel_size_m=(10.0, 10.0, 10.0))
        grid = NavigationGrid(shape=(3, 2, 1), lattice=lattice, obstacles=frozenset({(1, 0, 0)}))
        self.assertTrue(
            grid.segment_is_obstacle_free(lattice.center((0, 1, 0)), lattice.center((2, 1, 0)))
        )


if __name__ == "__main__":
    unittest.main()
