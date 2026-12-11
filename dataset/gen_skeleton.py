"""corpus-gen Stage 1: album skeletons from Foursquare check-ins.

Inputs:
  data/raw/dataset_WWW_Checkins_anonymized.txt  (user, venue_id, utc, tz_offset)
  data/raw/raw_POIs.txt                         (venue_id, lat, lng, category, country)
  train/*.txt                                   (the kit: city bounding boxes, per-city
                                                 POI/AOI/Labels vocabularies, gap/size stats)
  dataset/city_plan.json                        (albums per city; written by --plan)

Output:
  data/corpus/skeletons/album_XXX.parquet  — one row per photo:
    timestamp (ISO), POI, POI_cat, AOI, AOI_cat, city, district, lat, lng,
    Labels (the story's category), story_id (activity_N / Noise), Gap_from_prev
    — everything except Caption (stage 2) and key_photo (stage 3).
  eval_out/corpus_skeleton_report.txt       — skeleton-vs-kit validation report.

Usage:
  .venv/Scripts/python.exe -I dataset/gen_skeleton.py --plan    # write city_plan.json
  .venv/Scripts/python.exe -I dataset/gen_skeleton.py           # generate
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

RAW = ROOT / "data" / "raw"
SKEL = ROOT / "data" / "corpus" / "skeletons"
CITY_PLAN = Path(__file__).parent / "city_plan.json"

TRIP_GAP_H = 120.0         # hours (5 days): a kit album is a WEEKS-LONG stay
                           # (athens spans Jul 1-31), not a day trip
STORY_GAP_MIN = 90.0       # minutes between check-ins that start a new story
PHOTOS_PER_CHECKIN = (6, 14)   # a venue visit expands to this many photo rows
NOISE_RATE = 0.085


def kit_stats() -> dict:
    """The kit's own distributions: per-city bboxes, vocabularies, size/gap stats."""
    cities: dict[str, dict] = {}
    label_vocab: Counter = Counter()
    poi_cat_vocab: Counter = Counter()
    aoi_vocab: dict[str, Counter] = defaultdict(Counter)
    aoi_cat_vocab: Counter = Counter()
    story_sizes: list[int] = []
    album_size_pool: list[int] = []
    gaps_h: list[float] = []
    noise_style: list[str] = []
    for p in sorted(glob.glob(str(ROOT / "train" / "*.txt"))):
        df = pd.read_csv(p, sep="\t")
        city = str(df["city"].iloc[0])
        lat = df["lat"].astype(float)
        lng = df["lng"].astype(float)
        cities.setdefault(city, {
            "bbox": [float(lat.min()), float(lng.min()),
                     float(lat.max()), float(lng.max())],
            "albums": 0,
            "aois": sorted(df["AOI"].astype(str).unique().tolist())[:40],
            "districts": sorted(df["district"].astype(str).unique().tolist())[:40],
            "labels": sorted(df["Labels"].astype(str).unique().tolist()),
            "poi_cats": sorted(df["POI_cat"].astype(str).unique().tolist()),
        })
        cities[city]["albums"] += 1
        label_vocab.update(df["Labels"].astype(str).unique().tolist())
        poi_cat_vocab.update(df["POI_cat"].astype(str).unique().tolist())
        aoi_cat_vocab.update(df["AOI_cat"].astype(str).unique().tolist())
        for aoi in df["AOI"].astype(str).unique():
            aoi_vocab[city][aoi] += 1
        for sid, g in df.groupby("story_id"):
            story_sizes.append(len(g))
            if sid == "Noise":
                noise_style.extend(g["Caption"].astype(str).tolist()[:3])
        album_size_pool.append(len(df))
        ts = pd.to_datetime(df["timestamp"], format="ISO8601", utc=True,
                            errors="coerce").astype("int64")
        dts = np.diff(np.sort(ts.to_numpy())) / 3.6e12  # hours
        gaps_h.extend(dts[(dts > 0) & (dts < 48)].tolist())
    return {
        "cities": cities,
        "label_vocab": sorted(label_vocab),
        "poi_cat_vocab": sorted(poi_cat_vocab),
        "aoi_cat_vocab": sorted(aoi_cat_vocab),
        "story_size_p50": float(np.percentile(story_sizes, 50)),
        "story_size_p90": float(np.percentile(story_sizes, 90)),
        "story_size_max": int(max(story_sizes)),
        "story_size_pool": story_sizes,
        "album_size_p50": float(np.percentile(album_size_pool, 50)),
        "album_size_p10": float(np.percentile(album_size_pool, 10)),
        "album_size_p90": float(np.percentile(album_size_pool, 90)),
        "gap_h_p50": float(np.percentile(gaps_h, 50)),
        "gap_h_p90": float(np.percentile(gaps_h, 90)),
        "noise_examples": noise_style[:2],
    }


def write_city_plan(stats: dict, albums_per_city: int = 10) -> None:
    plan = {"albums_per_city": albums_per_city,
            "cities": {c: {"bbox": v["bbox"], "albums": albums_per_city}
                       for c, v in stats["cities"].items()}}
    CITY_PLAN.write_text(json.dumps(plan, indent=1), encoding="utf-8")
    print(f"city_plan.json: {len(plan['cities'])} cities x {albums_per_city} albums")


def load_venues(path: Path, wanted_bbox: dict[str, list[float]]) -> dict:
    """Stream raw_POIs.txt; keep venues inside any target city's bbox."""
    venues = {}
    boxes = [(c, v["bbox"]) for c, v in wanted_bbox.items()]
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 5:
                continue
            vid, lat_s, lng_s, cat, cc = parts[:5]
            try:
                lat, lng = float(lat_s), float(lng_s)
            except ValueError:
                continue
            for c, (minlat, minlng, maxlat, maxlng) in boxes:
                if minlat <= lat <= maxlat and minlng <= lng <= maxlng:
                    venues[vid] = (lat, lng, cat, c)
                    break
    return venues


def load_checkins(path: Path, venues: dict) -> dict[str, list]:
    """Stream check-ins; keep rows whose venue is a target venue, grouped by user."""
    by_user: dict[str, list] = defaultdict(list)
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4 or parts[1] not in venues:
                continue
            user, vid, utc_s, _tz = parts[:4]
            try:
                dt = datetime.strptime(utc_s, "%a %b %d %H:%M:%S %z %Y")
            except ValueError:
                continue
            by_user[user].append((dt, vid))
    return by_user


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--albums-per-city", type=int, default=10)
    args = ap.parse_args(argv)

    stats = kit_stats()
    if args.plan:
        write_city_plan(stats, args.albums_per_city)
        return 0

    plan = json.loads(CITY_PLAN.read_text(encoding="utf-8"))
    venues = load_venues(RAW / "raw_POIs.txt", plan["cities"])
    print(f"venues in target bboxes: {len(venues)}")

    # category mapping: Foursquare category names -> the kit's POI_cat
    # vocabulary.  Exact uppercase hits where they exist; the rest via
    # TF-IDF char-n-gram nearest neighbor with a similarity floor (venues
    # below the floor are dropped — the kit's stories are single-category).
    from sklearn.feature_extraction.text import TfidfVectorizer
    kit_cats = sorted(stats["poi_cat_vocab"])
    kit_set = set(kit_cats)
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4)).fit(
        [c.lower().replace("_", " ") for c in kit_cats])
    mat = vec.transform([c.lower().replace("_", " ") for c in kit_cats])
    fsq_cats = sorted({v[2] for v in venues.values()})
    cat_map: dict[str, str] = {}
    unmapped = 0
    for fc in fsq_cats:
        up = fc.upper().replace(" ", "_").replace("-", "_")
        if up in kit_set:
            cat_map[fc] = up
            continue
        sims = vec.transform([fc.lower()]) @ mat.T
        best = int(np.argmax(sims.toarray()[0]))
        if float(sims.toarray()[0][best]) >= 0.5:
            cat_map[fc] = kit_cats[best]
        else:
            unmapped += 1
    kept = {vid: v for vid, v in venues.items() if v[2] in cat_map}
    cov = len(kept) / max(1, len(venues))
    print(f"category mapping: {len(cat_map)}/{len(fsq_cats)} categories "
          f"({unmapped} below floor); venue coverage {cov * 100:.1f}%")
    venues = kept
    by_user = load_checkins(RAW / "dataset_WWW_Checkins_anonymized.txt", venues)
    print(f"users with in-city check-ins: {len(by_user)}")

    # -- synthesis ---------------------------------------------------------------
    rng = np.random.default_rng(20261212)

    # per-city vocabularies from the kit (POI names, AOIs, categories)
    city_poi_by_cat: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    city_aoi: dict[str, list[str]] = {}
    city_aoi_cat: dict[str, dict[str, str]] = defaultdict(dict)
    city_poi_to_labels: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    city_labels_all: dict[str, Counter] = defaultdict(Counter)
    city_tz: dict[str, str] = {}
    noise_pool: list[dict] = []
    for p in sorted(glob.glob(str(ROOT / "train" / "*.txt"))):
        df = pd.read_csv(p, sep="\t")
        city = str(df["city"].iloc[0])
        city_aoi[city] = sorted(df["AOI"].astype(str).unique().tolist())
        for (aoi, aoi_cat), g in df.groupby(["AOI", "AOI_cat"]):
            city_aoi_cat[city].setdefault(aoi, str(aoi_cat))
        for (poi, poi_cat, lbl) in df[["POI", "POI_cat", "Labels"]].itertuples(index=False):
            city_poi_by_cat[city][str(poi_cat)].append(str(poi))
            city_poi_to_labels[city][str(poi_cat)][str(lbl)] += 1
            city_labels_all[city][str(lbl)] += 1
        tzs = df["timestamp"].astype(str).str[-6:]
        city_tz[city] = tzs.mode().iloc[0] if len(tzs) else "+00:00"
        noise_rows = df[df["story_id"] == "Noise"]
        if len(noise_rows):
            noise_pool.append({
                "city": city,
                "rows": noise_rows[["POI", "POI_cat", "AOI", "AOI_cat",
                                    "district", "lat", "lng"]]
                .sample(min(30, len(noise_rows)), random_state=0)
                .to_dict("records"),
            })
    print(f"kit album sizes: p10={stats['album_size_p10']:.0f} "
          f"p50={stats['album_size_p50']:.0f} p90={stats['album_size_p90']:.0f}")

    def sample_size(rng_: np.random.Generator) -> int:
        pool = stats["story_size_pool"]
        return int(pool[rng_.integers(0, len(pool))])

    funnel = Counter()

    def synth_album(trip: list[tuple[datetime, str]], trip_city: str,
                    stats_: dict, rng_: np.random.Generator
                    ) -> tuple[pd.DataFrame | None, str]:
        """One trip -> one album frame (skeleton columns + labels)."""
        rows: list[dict] = []
        n_stories = 0
        # kit-faithful assembly: the album = the trip's check-ins grouped by
        # DAY; each day contributes 1-2 stories (its dominant venues), rows
        # sampled from the kit's per-day story-size distribution
        by_day: dict[str, list[tuple[datetime, str]]] = defaultdict(list)
        for dt, vid in trip:
            by_day[dt.strftime("%Y-%m-%d")].append((dt, vid))
        days = sorted(by_day)
        stories: list[list[tuple[datetime, str]]] = []
        for day in days:
            day_visits = by_day[day]
            per_venue: dict[str, list[tuple[datetime, str]]] = defaultdict(list)
            for dt, vid in day_visits:
                per_venue[vid].append((dt, vid))
            ranked = sorted(per_venue.values(), key=len, reverse=True)
            take = ranked[:2] if len(ranked) >= 2 and len(day_visits) >= 6 else ranked[:1]
            for visit in take:
                stories.append(sorted(visit))
        if not (4 <= len(stories) <= 60):
            return None, "stories"

        # the album's local timezone: the kit's offset for this city
        tz_off = city_tz.get(trip_city, "+00:00")

        # album row target from the kit's album-size distribution, allocated
        # across stories by visit duration (a real trip is shorter than a kit
        # album; the photos-per-visit expansion fills the target)
        for si, visit in enumerate(stories):
            v0 = visit[0][1]
            lat, lng, cat_raw, v_city = venues[v0]
            cat = cat_map[cat_raw]
            row_city = v_city if v_city in city_aoi else trip_city
            size = sample_size(rng_)
            cadence_s = float(rng_.uniform(45, 150))
            start = visit[0][0]
            poi_name = str(rng_.choice(
                city_poi_by_cat[row_city].get(cat, []) or
                city_poi_by_cat[row_city].get("OTHER", []) or
                list(city_poi_by_cat[row_city].values())[0]))
            aoi = str(rng_.choice(city_aoi.get(row_city, [""])))
            aoi_cat = city_aoi_cat[row_city].get(aoi, "DISTRICT")
            lbl_pool = city_poi_to_labels[row_city].get(cat) or \
                city_labels_all.get(row_city)
            if not lbl_pool:
                return None, "labels"
            lbls = list(lbl_pool.keys())
            weights = np.array(list(lbl_pool.values()), dtype=float)
            weights /= weights.sum()
            story_label = str(rng_.choice(lbls, p=weights))
            n_stories += 1
            sid = f"activity_{n_stories}"
            t = start
            for _ in range(size):
                rows.append({
                    "timestamp": t.strftime("%Y-%m-%dT%H:%M:%S.%f") + tz_off,
                    "POI": poi_name, "POI_cat": cat, "AOI": aoi,
                    "AOI_cat": aoi_cat, "city": row_city,
                    "district": str(rng_.choice(
                        stats_["cities"].get(row_city, {}).get("districts", [""]))) ,
                    "lat": lat + float(rng_.uniform(-0.001, 0.001)),
                    "lng": lng + float(rng_.uniform(-0.001, 0.001)),
                    "Labels": story_label, "story_id": sid,
                })
                t = t + timedelta(seconds=cadence_s * float(rng_.uniform(0.5, 1.8)))

        # noise: 1-2 blocks of 30-150 rows drawn from the kit's noise pool for
        # this city (real POI fields, noise captions added in stage 2)
        n_noise_blocks = int(rng_.integers(2, 5))
        city_noise = [entry for entry in noise_pool if entry["city"] == trip_city] or noise_pool
        for _ in range(n_noise_blocks):
            pool = city_noise[int(rng_.integers(0, len(city_noise)))]["rows"]
            if not pool:
                continue
            take = pool if len(pool) < 40 else \
                list(rng_.choice(pool, size=int(rng_.integers(60, 120)), replace=True))
            n_stories += 1
            for k, r in enumerate(take):
                r2 = dict(r)
                rows.append({"timestamp": r2.get("timestamp", ""),
                             "POI": r2["POI"], "POI_cat": r2["POI_cat"],
                             "AOI": r2["AOI"], "AOI_cat": r2["AOI_cat"],
                             "city": r2.get("city", trip_city),
                             "district": r2.get("district", ""),
                             "lat": r2["lat"], "lng": r2["lng"],
                             "Labels": r2.get("Labels", "other"),
                             "story_id": "Noise"})
                rows[-1]["timestamp"] = rows[-2]["timestamp"] if len(rows) > 1 \
                    else rows[-1]["timestamp"]
        if len(rows) < 800:
            return None, "rows"

        out = pd.DataFrame(rows)
        out = out.sort_values("timestamp", kind="stable").reset_index(drop=True)
        out["event_id"] = [f"evt_{i + 1:06d}" for i in range(len(out))]
        ts = pd.to_datetime(out["timestamp"], utc=True).astype("int64")
        gaps = [""] + [
            _fmt_gap((ts[i] - ts[i - 1]) / 1e9) for i in range(1, len(out))]
        out["Gap_from_prev"] = gaps
        return out, "ok"

    def _fmt_gap(seconds: float) -> str:
        s = max(1, int(seconds))
        if s < 60:
            return f"{s}s"
        if s < 3600:
            return f"{s // 60}m"
        if s < 86400:
            return f"{s // 3600}h"
        return f"{s // 86400}d"

    # -- assemble albums from trips ------------------------------------------------
    SKEL.mkdir(parents=True, exist_ok=True)
    per_city_target = plan["albums_per_city"]
    made: dict[str, int] = defaultdict(int)
    city_of_venue = {vid: v[3] for vid, v in venues.items()}
    users_sorted = sorted(by_user)
    rng.shuffle(users_sorted)
    album_idx = 0
    report: list[str] = []
    attempts = 0
    diag: Counter = Counter()
    diag["users"] = len(users_sorted)
    diag["users_ge12"] = sum(1 for u in users_sorted if len(by_user[u]) >= 12)
    for user in users_sorted:
        if all(made[c] >= per_city_target for c in made) \
                and len(made) >= len(plan["cities"]):
            break
        checks = by_user[user]
        if len(checks) < 12:
            diag["user_lt12"] += 1
            continue
        checks = sorted(checks, key=lambda x: x[0])
        trips: list[list[tuple[datetime, str]]] = []
        cur = [checks[0]]
        for prev, nxt in zip(checks, checks[1:]):
            if (nxt[0] - prev[0]).total_seconds() > TRIP_GAP_H * 3600:
                trips.append(cur)
                cur = [nxt]
            else:
                cur.append(nxt)
        trips.append(cur)
        diag["trips"] += len(trips)
        diag["trips_ge8"] += sum(1 for tr in trips if len(tr) >= 8)
        for trip in trips:
            if len(trip) < 8:
                continue
            diag["trip_ge8_seen"] += 1
            trip_city = city_of_venue.get(trip[0][1], "")
            if trip_city not in plan["cities"]:
                diag["trip_city_out"] += 1
                continue
            if made[trip_city] >= per_city_target:
                diag["trip_city_full"] += 1
                continue
            attempts += 1
            diag["attempts"] += 1
            out, reason = synth_album(sorted(trip), trip_city, stats, rng)
            funnel[reason or "ok"] += 1
            if out is None:
                continue
            album_idx += 1
            made[trip_city] += 1
            out.to_csv(SKEL / f"album_{album_idx:03d}.tsv", sep="	", index=False)
            report.append(f"album_{album_idx:03d}: {trip_city} rows={len(out)} "
                          f"stories={out[out['story_id'] != 'Noise']['story_id'].nunique()} "
                          f"noise={int((out['story_id'] == 'Noise').sum())}")
        if attempts > 60000:
            break

    lines = [f"albums written: {album_idx}",
             f"diag: {dict(diag)}",
             f"funnel: {dict(funnel)}", ""] + report[:60]
    (ROOT / "eval_out" / "corpus_skeleton_report.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:8]))
    print(f"... full report: eval_out/corpus_skeleton_report.txt "
          f"({len(lines) - 2} albums listed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
