import geopandas as gpd
import pytest
from shapely import Point, Polygon, box

from segger.io import utils
from segger.io.utils import fix_invalid_geometry, resort_coordinates

OUTLINE_WITH_SPIKE = [
    (0, 0), (10, 0), (10, 5), (11, 5), (10, 5), (10, 10),
    (7, 10), (7, 3), (3, 3), (3, 10), (0, 10),
]


def test_fix_invalid_geometry_repairs_concave_spike_without_reshaping(caplog):
    outline = OUTLINE_WITH_SPIKE
    spiky = Polygon(outline)
    expected = Polygon([vertex for vertex in outline if vertex != (11, 5)])
    neighbour = box(4, 5, 6, 9)

    cells = gpd.GeoDataFrame(
        geometry=[spiky, neighbour], index=["u_shape", "neighbour"]
    )
    repaired = fix_invalid_geometry(cells.copy()).geometry["u_shape"]

    assert repaired.is_valid
    assert repaired.equals(expected)
    assert repaired.intersection(neighbour).area == 0.0
    assert repaired.contains(Point(1, 5))
    assert repaired.area == expected.area
    assert "Repaired 1 invalid boundary polygons." in caplog.text


def test_fix_invalid_geometry_preserves_holes():
    outline = OUTLINE_WITH_SPIKE
    hole = [(1, 4), (2, 4), (2, 8), (1, 8)]
    spiky = Polygon(outline, [hole])
    expected = Polygon([vertex for vertex in outline if vertex != (11, 5)], [hole])

    cells = gpd.GeoDataFrame(geometry=[spiky])
    repaired = fix_invalid_geometry(cells).geometry.iloc[0]

    assert repaired.is_valid
    assert repaired.equals(expected)
    assert len(repaired.interiors) == 1
    assert repaired.area == expected.area


def test_fix_invalid_geometry_removes_inward_spike():
    outline = [(0, 0), (10, 0), (10, 10), (0, 10), (0, 5), (5, 5), (0, 5)]
    cells = gpd.GeoDataFrame(geometry=[Polygon(outline)])

    repaired = fix_invalid_geometry(cells).geometry.iloc[0]

    assert repaired.is_valid
    assert repaired.equals(box(0, 0, 10, 10))


def test_fix_invalid_geometry_keeps_largest_part():
    poly = Polygon([(0, 10), (10, 4), (2, 1), (9, 3), (3, 9)])
    cells = gpd.GeoDataFrame(geometry=[poly])

    repaired = fix_invalid_geometry(cells).geometry.iloc[0]

    assert repaired.is_valid
    assert repaired.area == pytest.approx(3.5455, abs=1e-3)


def test_resort_coordinates_restores_star_shaped_polygon():
    poly = Polygon([(0, 0), (4, 3), (0, 3), (4, 0)])

    repaired = resort_coordinates(poly)

    assert repaired.is_valid
    assert repaired.equals(box(0, 0, 4, 3))


def test_fix_invalid_geometry_falls_back_to_resort_coordinates(monkeypatch):
    poly = Polygon([(0, 0), (4, 3), (0, 3), (4, 0)])

    def fail(_):
        raise ValueError("buffer(0) failed")

    monkeypatch.setattr(utils, "fix_self_intersection", fail)
    cells = gpd.GeoDataFrame(geometry=[poly])
    repaired = fix_invalid_geometry(cells).geometry.iloc[0]

    assert repaired.is_valid
    assert repaired.equals(box(0, 0, 4, 3))
