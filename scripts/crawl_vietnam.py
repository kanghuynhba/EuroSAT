"""Crawl EuroSAT-style tiles of Vietnam (Person A, self-collected data).

    python scripts/crawl_vietnam.py --per-class 50

Same sensor and scale as EuroSAT: Sentinel-2 L2A true-colour ("visual", 10 m/pixel),
64x64 pixels = 640 x 640 m, dry-season scenes with little cloud.
Imagery:   Element84 Earth Search (public Sentinel-2 COGs on AWS, Copernicus data, free and open).
Locations: hand-picked Vietnamese regions per class; Highway, River and Industrial from OpenStreetMap.
Label check: ESA WorldCover 2021 (10 m land cover) must agree with the class (rules below).
Cloud check: Sentinel-2 scene classification (SCL) band, plus a haze check on the darkest pixels.

Writes data/vietnam/<Class>/<Class>_vn_<n>.jpg, data/vietnam/metadata.csv and
data/vietnam/review/<Class>_batch<k>.jpg (contact sheets of each crawl round).
Locations listed in data/vietnam/rejected.csv (removed in review) are never picked again. Auto-labels are a first pass:
look through the contact sheets and delete wrong tiles before using them.
"""
import argparse
import concurrent.futures as cf
import math
import os
import random
import time

import numpy as np
import pandas as pd
import rasterio
import requests
from PIL import Image
from pystac_client import Client
from rasterio.warp import transform as warp
from rasterio.windows import Window, from_bounds

os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", AWS_NO_SIGN_REQUEST="YES",
                  CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif", GDAL_HTTP_MAX_RETRY="3")

OUT = "data/vietnam"
STAC = "https://earth-search.aws.element84.com/v1"
DATES = "2023-11-01/2025-04-30"
WC_URL = ("https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
          "ESA_WorldCover_10m_2021_v200_{}_Map.tif")
OVERPASS = ["https://overpass-api.de/api/interpreter",  # main server, then public mirrors
            "https://overpass.kumi.systems/api/interpreter",
            "https://overpass.private.coffee/api/interpreter"]
HALF = 32  # 64 px tile
# WorldCover codes
TREE, SHRUB, GRASS, CROP, BUILT, BARE, WATER, WETLAND, MANGROVE = 10, 20, 30, 40, 50, 60, 80, 90, 95

# (lon_min, lat_min, lon_max, lat_max)
REGIONS = {
    "Forest": [(107.20, 11.35, 107.50, 11.60),   # Cat Tien
               (105.95, 17.40, 106.30, 17.65),   # Phong Nha - Ke Bang
               (108.30, 12.30, 108.60, 12.50),   # Chu Yang Sin
               (104.50, 18.90, 104.90, 19.15),   # Pu Mat
               (107.75, 16.10, 107.90, 16.25)],  # Bach Ma
    "AnnualCrop": [(105.20, 10.40, 105.70, 10.80),   # An Giang / Dong Thap rice
                   (105.80, 10.60, 106.10, 10.90),   # Dong Thap Muoi (Long An)
                   (106.20, 20.35, 106.55, 20.60),   # Thai Binh
                   (106.00, 20.20, 106.30, 20.45)],  # Nam Dinh
    "PermanentCrop": [(107.85, 12.55, 108.15, 12.80),  # Dak Lak coffee
                      (107.90, 11.50, 108.20, 11.70),  # Di Linh coffee/tea
                      (106.70, 11.60, 107.00, 11.90),  # Binh Phuoc cashew/rubber
                      (106.20, 10.10, 106.50, 10.30),  # Ben Tre coconut
                      (107.90, 13.90, 108.10, 14.10)],  # Gia Lai coffee
    "Pasture": [(104.55, 20.75, 104.75, 20.95),   # Moc Chau grassland
                (105.35, 21.05, 105.45, 21.15),   # Ba Vi
                (108.80, 11.50, 109.00, 11.75)],  # Ninh Thuan grazing
    "HerbaceousVegetation": [(108.70, 11.20, 109.00, 11.60),   # Ninh Thuan scrub
                             (108.00, 10.90, 108.40, 11.20),   # Binh Thuan
                             (103.50, 21.30, 103.90, 21.60)],  # Northwest highlands
    "Residential": [(105.80, 20.98, 105.88, 21.05),   # Ha Noi
                    (106.62, 10.75, 106.72, 10.82),   # Ho Chi Minh City
                    (108.19, 16.03, 108.24, 16.08),   # Da Nang
                    (106.66, 20.83, 106.71, 20.87),   # Hai Phong
                    (105.74, 10.02, 105.79, 10.05)],  # Can Tho
    "SeaLake": [(107.05, 11.10, 107.20, 11.20),   # Tri An lake
                (106.25, 11.35, 106.35, 11.50),   # Dau Tieng lake
                (104.95, 21.80, 105.10, 21.95),   # Thac Ba lake
                (109.25, 12.10, 109.45, 12.30)],  # sea off Nha Trang
}
RIVERS = "Hồng|Tiền|Hậu|Đồng Nai|Sài Gòn|Đà|Lô|Mã|Cả|Thu Bồn|Hương|Đuống|Thái Bình|Vàm Cỏ Đông|Gâm"


def frac(wc, *codes):
    return float(np.isin(wc, codes).mean())


# WorldCover agreement rule per class (fractions of the 640 x 640 m tile)
RULES = {
    "Forest": lambda w: frac(w, TREE) >= 0.90,
    "AnnualCrop": lambda w: frac(w, CROP) >= 0.85,
    "PermanentCrop": lambda w: frac(w, CROP, TREE) >= 0.85 and frac(w, TREE) <= 0.85 and frac(w, BUILT) < 0.05,
    "Pasture": lambda w: frac(w, GRASS) >= 0.50 and frac(w, BUILT) < 0.05,
    "HerbaceousVegetation": lambda w: frac(w, GRASS, SHRUB) >= 0.60 and frac(w, BUILT) < 0.05,
    "Residential": lambda w: frac(w, BUILT) >= 0.60,
    "Industrial": lambda w: frac(w, BUILT) >= 0.40,
    "SeaLake": lambda w: frac(w, WATER) >= 0.95,
    "River": lambda w: 0.08 <= frac(w, WATER) <= 0.70,
    "Highway": lambda w: frac(w, WATER) < 0.20,
}


def overpass(query):
    q = f'[out:json][timeout:180];area["ISO3166-1"="VN"][admin_level=2]->.vn;{query}'
    for attempt in range(6):  # public Overpass servers sometimes answer 502/504 when busy
        try:
            r = requests.post(OVERPASS[attempt % len(OVERPASS)], data={"data": q}, timeout=240,
                              headers={"User-Agent": "eurosat-student-project"})
        except requests.RequestException:
            continue
        if r.status_code not in (429, 502, 503, 504):
            break
        time.sleep(20)
    r.raise_for_status()
    return r.json()["elements"]


def osm_points(cls, rng):
    if cls == "Highway":
        els = overpass('way["highway"="motorway"](area.vn);out geom;')
        pts = [(n["lon"], n["lat"]) for e in els for n in e.get("geometry", [])]
    elif cls == "River":
        els = overpass(f'way["waterway"="river"]["name"~"^Sông ({RIVERS})$"](area.vn);out geom;')
        pts = [(n["lon"], n["lat"]) for e in els for n in e.get("geometry", [])]
    else:  # Industrial: OSM industrial areas at least ~500 m across
        els = overpass('wr["landuse"="industrial"](area.vn);out bb;')
        pts = [((e["bounds"]["minlon"] + e["bounds"]["maxlon"]) / 2, (e["bounds"]["minlat"] + e["bounds"]["maxlat"]) / 2)
               for e in els if "bounds" in e and e["bounds"]["maxlon"] - e["bounds"]["minlon"] > 0.005
               and e["bounds"]["maxlat"] - e["bounds"]["minlat"] > 0.005]
    rng.shuffle(pts)
    return pts


def region_points(cls, rng, n):
    boxes = REGIONS[cls]
    return [(rng.uniform(b[0], b[2]), rng.uniform(b[1], b[3])) for b in (boxes[i % len(boxes)] for i in range(n))]


_items = {}


def scenes(lon, lat, newest=False):
    """Low-cloud dry-season scenes covering this 0.5-degree cell (cached).
    newest=True: most recent first (for Highway, so newly opened expressways are visible)."""
    key = (math.floor(lon * 2), math.floor(lat * 2), newest)
    if key not in _items:
        cell = [key[0] / 2, key[1] / 2, key[0] / 2 + 0.5, key[1] / 2 + 0.5]
        search = Client.open(STAC).search(collections=["sentinel-2-l2a"], bbox=cell, datetime=DATES,
                                          query={"eo:cloud_cover": {"lt": 15}},
                                          sortby=[{"field": "properties.datetime", "direction": "desc"} if newest else
                                                  {"field": "properties.eo:cloud_cover", "direction": "asc"}],
                                          max_items=8)
        _items[key] = list(search.items())
    return _items[key]


def hazy(rgb, cls):
    # thin haze lifts the darkest pixels; clear vegetation/water tiles have them near 10-15
    # (built-up tiles can be legitimately bright, so they get a looser limit)
    limit = {"Residential": 50, "Industrial": 50, "Forest": 22}.get(cls, 30)
    if np.percentile(rgb.min(axis=2), 5) > limit:
        return True
    # vegetation classes: bright white patches are cloud, sand, quarries or roofs (found in manual review)
    bright = {"Forest": 0.005, "HerbaceousVegetation": 0.01, "Pasture": 0.01, "PermanentCrop": 0.01}
    return cls in bright and (rgb.min(axis=2) > 170).mean() > bright[cls]


def read_tile(item, lon, lat, cls):
    """64x64 RGB around (lon, lat), or None if it falls off the scene or has cloud or haze."""
    with rasterio.open(item.assets["visual"].href) as ds:
        xs, ys = warp("EPSG:4326", ds.crs, [lon], [lat])
        row, col = ds.index(xs[0], ys[0])
        if not (HALF <= row < ds.height - HALF and HALF <= col < ds.width - HALF):
            return None
        rgb = ds.read(window=Window(col - HALF, row - HALF, 2 * HALF, 2 * HALF)).transpose(1, 2, 0)
    if (rgb.sum(axis=2) == 0).mean() > 0 or hazy(rgb, cls):   # nodata at scene edge, or haze
        return None
    with rasterio.open(item.assets["scl"].href) as ds:  # 20 m scene classification
        xs, ys = warp("EPSG:4326", ds.crs, [lon], [lat])
        row, col = ds.index(xs[0], ys[0])
        scl = ds.read(1, window=Window(col - HALF // 2, row - HALF // 2, HALF, HALF))
    # 0 nodata, 1 saturated, 3 cloud shadow, 8/9 cloud, 10 cirrus
    if scl.size == 0 or np.isin(scl, [0, 1, 3, 8, 9, 10]).mean() > 0.02:
        return None
    return rgb


def worldcover(lon, lat):
    d = 320 / 111320  # half tile (320 m) in degrees of latitude
    dx = d / math.cos(math.radians(lat))
    tile = f"N{math.floor(lat / 3) * 3:02d}E{math.floor(lon / 3) * 3:03d}"
    with rasterio.open(WC_URL.format(tile)) as ds:
        return ds.read(1, window=from_bounds(lon - dx, lat - d, lon + dx, lat + d, ds.transform))


def try_point(cls, lon, lat):
    try:
        wc = worldcover(lon, lat)
        if wc.size == 0 or not RULES[cls](wc):
            return None
        for item in scenes(lon, lat, newest=cls == "Highway")[:4]:
            rgb = read_tile(item, lon, lat, cls)
            if rgb is not None:
                fr = {k: round(frac(wc, v), 3) for k, v in
                      [("tree", TREE), ("crop", CROP), ("grass", GRASS), ("shrub", SHRUB), ("built", BUILT), ("water", WATER)]}
                return dict(lon=round(lon, 5), lat=round(lat, 5), scene=item.id,
                            date=item.properties["datetime"][:10], cloud=item.properties["eo:cloud_cover"], **fr), rgb
    except Exception as e:  # network hiccup or tile outside coverage: skip this point
        print(f"  skip {cls} {lon:.4f},{lat:.4f}: {type(e).__name__}", flush=True)
    return None


def contact_sheet(cls, paths):
    cols = 10
    sheet = Image.new("RGB", (cols * 66, math.ceil(len(paths) / cols) * 66), "white")
    for i, p in enumerate(paths):
        sheet.paste(Image.open(p), ((i % cols) * 66 + 1, (i // cols) * 66 + 1))
    sheet.resize((sheet.width * 2, sheet.height * 2), Image.NEAREST).save(f"{OUT}/review/{cls}.jpg", quality=92)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-class", type=int, default=50)
    parser.add_argument("--classes", nargs="*", default=sorted(RULES))
    parser.add_argument("--batch", type=int, default=1, help="crawl round, so new tiles can be reviewed on their own")
    args = parser.parse_args()
    rng = random.Random(42)
    os.makedirs(f"{OUT}/review", exist_ok=True)
    meta_path = f"{OUT}/metadata.csv"
    rows = pd.read_csv(meta_path).to_dict("records") if os.path.exists(meta_path) else []
    rejected = pd.read_csv(f"{OUT}/rejected.csv").to_dict("records") if os.path.exists(f"{OUT}/rejected.csv") else []
    taken = {(round(r["lon"] / 0.007), round(r["lat"] / 0.007)) for r in rows + rejected}  # >= ~700 m apart

    for cls in args.classes:
        os.makedirs(f"{OUT}/{cls}", exist_ok=True)
        have = [r for r in rows if r["label"] == cls]
        if len(have) >= args.per_class:
            print(f"{cls}: already {len(have)}", flush=True)
            continue
        cands = osm_points(cls, rng) if cls in ("Highway", "River", "Industrial") else region_points(cls, rng, 2000)
        cands = [p for p in cands if (round(p[0] / 0.007), round(p[1] / 0.007)) not in taken]
        # dedupe candidates on the same ~700 m grid, keep order
        seen, uniq = set(), []
        for p in cands:
            k = (round(p[0] / 0.007), round(p[1] / 0.007))
            if k not in seen:
                seen.add(k)
                uniq.append(p)
        print(f"{cls}: {len(uniq)} candidates, need {args.per_class - len(have)}", flush=True)
        with cf.ThreadPoolExecutor(8) as pool:
            for start in range(0, len(uniq), 64):
                for res in pool.map(lambda p: try_point(cls, *p), uniq[start:start + 64]):
                    if res is None or len(have) >= args.per_class:
                        continue
                    info, rgb = res
                    k = (round(info["lon"] / 0.007), round(info["lat"] / 0.007))
                    if k in taken:
                        continue
                    taken.add(k)
                    num = max([int(r["image"].split("_")[-1][:-4]) for r in have] + [0]) + 1
                    name = f"{cls}_vn_{num}.jpg"
                    Image.fromarray(rgb).save(f"{OUT}/{cls}/{name}", quality=95)
                    row = dict(image=f"{cls}/{name}", label=cls, batch=args.batch, **info)
                    have.append(row)
                    rows.append(row)
                print(f"  {cls}: {len(have)}/{args.per_class} after {min(start + 64, len(uniq))} candidates", flush=True)
                pd.DataFrame(rows).to_csv(meta_path, index=False)
                if len(have) >= args.per_class:
                    break
        new = [f"{OUT}/{r['image']}" for r in have if r.get("batch", 1) == args.batch]
        if new:
            contact_sheet(f"{cls}_batch{args.batch}", new)

    df = pd.DataFrame(rows)
    df.to_csv(meta_path, index=False)
    print(df["label"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
