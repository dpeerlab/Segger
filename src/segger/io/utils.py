import logging

from numpy.typing import ArrayLike
import geopandas as gpd
import numpy as np
import skimage
import shapely
import cv2

logger = logging.getLogger(__name__)

def masks_to_contours(masks: ArrayLike) -> np.ndarray:
    """
    Convert labeled mask image to contours with cell ID annotations.

    Parameters
    ----------
    masks : np.ndarray
        A 2D array of labeled masks where each label corresponds to a cell.

    Returns
    -------
    np.ndarray
        An array of contour points with associated cell IDs.
    """
    # Get contour vertices from masks image
    props = skimage.measure.regionprops(masks.T)
    contours = []
    for p in props:
        # Get largest contour with label
        lbl_contours = cv2.findContours(
            np.pad(p.image, 0).astype('uint8'),
            cv2.RETR_LIST,
            cv2.CHAIN_APPROX_SIMPLE,
        )[0]
        contour = sorted(lbl_contours, key=lambda c: c.shape[0])[-1]
        if contour.shape[0] > 2:
            contour = np.hstack([
                np.squeeze(contour)[:, ::-1] + p.bbox[:2],  # vertices
                np.full((contour.shape[0], 1), p.label)  # ID
            ])
            contours.append(contour)
    contours = np.concatenate(contours)
    
    return contours


def contours_to_polygons(
    x: ArrayLike,
    y: ArrayLike,
    ids: ArrayLike,
) -> gpd.GeoDataFrame:
    """
    Convert contour vertices into Shapely polygons.

    Parameters
    ----------
    x : ArrayLike of shape (N,)
        x-coordinates of contour vertices.
    y : ArrayLike of shape (N,)
        y-coordinates of contour vertices.
    ids : ArrayLike of shape (N,)
        Cell ID for each (x, y) vertex. Contiguous vertices share the same ID.

    Returns
    -------
    gpd.GeoDataFrame
        GeoDataFrame containing Shapely polygons, indexed by unique cell ID.
    """
    x = np.asarray(x)
    y = np.asarray(y)
    ids = np.asarray(ids)

    splits = np.where(ids[:-1] != ids[1:])[0] + 1
    geometry_offset = np.hstack([0, splits, len(ids)])
    part_offset = np.arange(len(np.unique(ids)) + 1)
    polygons = shapely.from_ragged_array(
        shapely.GeometryType.POLYGON,
        coords=np.stack([x, y]).T.copy(order='C'),
        offsets=(geometry_offset, part_offset),
    )

    indices = np.sort(np.unique(ids, return_index=True)[1])
    return gpd.GeoDataFrame(geometry=polygons, index=ids[indices])


def resort_coordinates(poly: shapely.Polygon) -> shapely.Polygon:
    """
    Sort a polygon's exterior coordinates in counter-clockwise order.

    Parameters
    ----------
    poly : shapely.Polygon
        Polygon whose exterior ring is to be resorted.

    Returns
    -------
    shapely.Polygon
        Polygon with counter-clockwise sorted exterior coordinates.
    """
    coords = np.asarray(poly.exterior.xy).T
    cx, cy = coords.mean(axis=0)
    angles = np.arctan2(coords[:,1] - cy, coords[:,0] - cx)
    sorted_coords = coords[np.argsort(angles)]

    return shapely.Polygon(sorted_coords)


def fix_self_intersection(poly: shapely.Polygon) -> shapely.Polygon:
    """
    Attempts to fix self-intersecting polygons using buffer(0), keeping the
    largest polygonal part. Falls back to make_valid if buffer(0) returns
    multiple parts or no valid Polygon. Raises if fixing failed.
    """
    if poly.is_valid:
        return poly

    # buffer(0) is a common trick to fix self-intersections and preserves holes
    fixed_poly = poly.buffer(0)
    if (fixed_poly.geom_type == 'Polygon') and fixed_poly.is_valid:
        return fixed_poly

    # buffer(0) can discard area when the repair splits the polygon; make_valid
    # exposes all parts so the largest polygonal one can be chosen explicitly.
    repaired = shapely.make_valid(poly)
    parts = shapely.get_parts(shapely.get_parts(repaired))
    polygons = parts[shapely.get_type_id(parts) == shapely.GeometryType.POLYGON]
    if len(polygons) > 0:
        fixed_poly = max(polygons, key=shapely.area)
        if fixed_poly.is_valid:
            return fixed_poly

    raise Exception("Running the Zero-Distance Buffer failed to handle the error")


def fix_invalid_geometry(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Fix invalid geometries by attempting buffer(0) first, and resorting
    exterior coordinates only when buffer(0) cannot repair the polygon.
    """
    # Identify initial invalid geometries
    mask = ~gdf.geometry.is_valid
    if not mask.any(): return gdf

    fixed = []
    for geom in gdf.geometry[mask]:
        try:
            fixed.append(fix_self_intersection(geom))
        except Exception:
            repaired = resort_coordinates(geom)
            if not repaired.is_valid:
                raise
            fixed.append(repaired)

    gdf.loc[mask, gdf.geometry.name] = fixed
    logger.warning("Repaired %d invalid boundary polygons.", int(mask.sum()))

    return gdf


def merge_polygons_per_id(
    gdf: gpd.GeoDataFrame,
    ratio: float = 0.3,
) -> gpd.GeoDataFrame:
    """
    Return one polygon per index label. Labels with several polygons (e.g. a
    cell with multiple nuclei) get the concave hull of all their parts,
    unioned with the parts so that none is cut off.
    """
    dup = gdf.index.duplicated(keep=False)
    if not dup.any(): return gdf

    merged = {}
    for label, parts in gdf.geometry[dup].groupby(level=0):
        parts = list(parts)
        hull = shapely.concave_hull(shapely.MultiPolygon(parts), ratio=ratio)
        poly = shapely.union_all([shapely.make_valid(hull), *parts])
        # fall back to the convex hull if the parts do not join into one polygon
        merged[label] = poly if poly.geom_type == 'Polygon' else poly.convex_hull

    out = gdf[~gdf.index.duplicated()].copy()
    out.loc[list(merged), out.geometry.name] = gpd.GeoSeries(
        list(merged.values()), index=list(merged), crs=out.crs)
    return out
