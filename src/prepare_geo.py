"""Build data/geo/study_area.geojson (the boundaries drawn in Fig. 1) from the raw downloads.

Only needed to rebuild that file; make_figures.py reads the small GeoJSON, not the raw data.

Raw inputs (in one folder, passed with --raw):
  hybas_au_lev12_v1c.shp (+ .dbf .shx .prj)   HydroBASINS level 12, Australasia
                                              https://www.hydrosheds.org/products/hydrobasins
  city_Jakarta_*.json                          the five mainland city boundaries of DKI Jakarta,
                                              OpenStreetMap via Nominatim (polygon_geojson=1)

  pip install shapely pyshp
  python src/prepare_geo.py --raw <folder>

Output features: "land" (land in the map frame), "jakarta" (mainland Jakarta, land only) and
"drainage" (Jakarta plus every level-12 basin upstream of a basin overlapping Jakarta).
"""
import argparse, glob, json
from pathlib import Path

import shapefile                                   # pyshp
from shapely.geometry import box, mapping, shape
from shapely.ops import unary_union

FRAME = box(106.3, -6.95, 107.5, -5.85)            # map extent of Fig. 1, with a margin


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--raw", type=Path, required=True)
    a.add_argument("--out", type=Path, default=Path("data/geo/study_area.geojson"))
    cfg = a.parse_args()

    shp = glob.glob(str(cfg.raw / "**" / "*lev12*.shp"), recursive=True)[0]
    basins = [(s.record.as_dict(), shape(s.shape.__geo_interface__).buffer(0))
              for s in shapefile.Reader(shp).iterShapeRecords(bbox=[105.9, -7.6, 107.9, -5.7])]
    land = unary_union([g for _, g in basins])
    cities = [shape(json.load(open(f, encoding="utf8"))[0]["geojson"]).buffer(0)
              for f in sorted(glob.glob(str(cfg.raw / "city_*.json")))]
    jakarta = unary_union(cities).intersection(land)

    # walk upstream from every basin that overlaps Jakarta by more than 5% of its area
    geom = {d["HYBAS_ID"]: g for d, g in basins}
    upstream = {}
    for d, _ in basins:
        upstream.setdefault(d["NEXT_DOWN"], []).append(d["HYBAS_ID"])
    seen, queue = set(), [d["HYBAS_ID"] for d, g in basins if g.intersection(jakarta).area > 0.05 * g.area]
    while queue:
        i = queue.pop()
        if i not in seen:
            seen.add(i)
            queue += upstream.get(i, [])
    drainage = unary_union([geom[i] for i in seen]).union(jakarta)

    feats = []
    for name, g, src in [("land", land.intersection(FRAME), "HydroBASINS level 12"),
                         ("jakarta", jakarta, "OpenStreetMap city boundaries, clipped to HydroBASINS land"),
                         ("drainage", drainage, "HydroBASINS level 12, upstream of Jakarta")]:
        g = g.simplify(0.0005, preserve_topology=True)
        feats.append({"type": "Feature", "properties": {"name": name, "source": src},
                      "geometry": mapping(g)})
    cfg.out.parent.mkdir(parents=True, exist_ok=True)
    gj = {"type": "FeatureCollection",
          "attribution": "HydroBASINS (Lehner & Grill 2013, hydrosheds.org, CC BY 4.0); "
                         "Data (c) OpenStreetMap contributors, ODbL 1.0",
          "features": feats}
    cfg.out.write_text(json.dumps(gj, separators=(",", ":")), encoding="utf8")
    print(f"{len(basins)} basins read, {len(seen)} drain through Jakarta; wrote {cfg.out} "
          f"({cfg.out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
