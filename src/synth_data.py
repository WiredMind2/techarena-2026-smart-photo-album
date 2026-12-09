"""Synthetic album generator for local development and tests.

Produces albums shaped like the competition schema described in the brief
(exact field labels from the brief; KIT: real column names and category
vocabulary will come from the starter kit and replace the ones here).

Ground-truth label columns use the same names the pipeline outputs
(``story_id`` / ``story_type`` / ``key_photo``) plus a unique per-photo
``event_id`` (the brief says outputs must carry the row's event_id, so the
scorer can align rows regardless of order).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SCHEMA_COLUMNS = [
    "AOI",
    "AOI category",
    "POI",
    "POI category",
    "city",
    "district",
    "geographical location latitude",
    "geographical location longitude",
    "timestamp",
    "caption",
]

SYNTH_TYPES = [
    "travel",
    "concert",
    "birthday_party",
    "amusement_park",
    "art_exhibition",
]

_PHONE = ("Pixel 8", "iPhone 15", "Galaxy S24", "Mi 13")
_SETTINGS = ("f/1.8 ISO200", "f/2.2 ISO400", "f/1.8 ISO64", "f/2.8 ISO800")

_CAPTION_BITS = {
    "travel": ("old town street", "mountain view", "harbour promenade", "road trip stop", "local market"),
    "concert": ("stage lights", "crowd near the stage", "sound check", "encore moment", "merch stand queue"),
    "birthday_party": ("cake with candles", "gift table", "balloons in the living room", "family toast", "party games"),
    "amusement_park": ("roller coaster loop", "ferris wheel", "carousel horses", "queue for the drop tower", "park entrance gate"),
    "art_exhibition": ("gallery hall", "oil painting close-up", "sculpture installation", "opening speech", "visitor with brochure"),
}

_POIS = {
    "travel": ["Old Town", "Mountain Trail", "Harbour", "Market Square"],
    "concert": ["Arena Hall", "Main Stage", "Side Stage"],
    "birthday_party": ["Home Garden", "Living Room"],
    "amusement_park": ["Adventure Park", "Ferris Plaza"],
    "art_exhibition": ["City Gallery", "Modern Art Wing"],
}

_POI_CAT = {
    "travel": "landmark",
    "concert": "event venue",
    "birthday_party": "residential",
    "amusement_park": "theme park",
    "art_exhibition": "museum",
}

_AOI = {"travel": "Downtown", "concert": "Event District", "birthday_party": "Suburbs", "amusement_park": "Leisure Zone", "art_exhibition": "Culture Quarter"}

_CITIES = ["Krakow", "Warsaw", "Gdansk", "Prague", "Vienna"]
_CITY_CENTER = {
    "Krakow": (50.0647, 19.9450),
    "Warsaw": (52.2297, 21.0122),
    "Gdansk": (54.3520, 18.6466),
    "Prague": (50.0755, 14.4378),
    "Vienna": (48.2082, 16.3738),
}


def make_album(
    n_stories: int = 6,
    seed: int = 0,
    intruder_rate: float = 0.05,
    isolated_noise: int = 3,
    photos_per_story: tuple[int, int] = (8, 50),
) -> pd.DataFrame:
    """One synthetic album: ground-truth stories + noise photos.

    Stories are single-POI, single-city (matches the real kit data:
    within-story POI change measured at ~1% on 2026-12-09).  Keys sit at
    even time positions — the synthetic analogue of narrative milestones.
    """
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    labels: list[dict] = []
    clock = pd.Timestamp("2026-05-01 09:00", tz="UTC")

    for s in range(n_stories):
        stype = SYNTH_TYPES[s % len(SYNTH_TYPES)]
        city = _CITIES[s % len(_CITIES)]
        lat0, lon0 = _CITY_CENTER[city]
        n_photos = int(rng.integers(photos_per_story[0], photos_per_story[1] + 1))
        pois = _POIS[stype]
        poi = pois[int(rng.integers(0, len(pois)))]

        gap_minutes = 6.0 if stype == "travel" else 3.0
        k_keys = int(np.clip(round(n_photos * rng.uniform(0.08, 0.3)), 1, 15))
        # Keys sit at distinct sub-events: spread them apart.
        sub_event_centers = np.linspace(0, n_photos - 1, k_keys).astype(int)
        key_slots = set(sub_event_centers.tolist())

        for j in range(n_photos):
            bit = _CAPTION_BITS[stype][int(rng.integers(0, len(_CAPTION_BITS[stype])))]
            jitter_lat = float(rng.normal(0, 0.003))
            jitter_lon = float(rng.normal(0, 0.003))
            caption = (
                f"{bit} in {poi}, {'sunny' if rng.random() < 0.5 else 'cloudy'} day, "
                f"taken with {_PHONE[int(rng.integers(0, 4))]} {_SETTINGS[int(rng.integers(0, 4))]}"
            )
            is_key = j in key_slots
            rows.append(
                {
                    "AOI": _AOI[stype],
                    "AOI category": "poi area",
                    "POI": poi,
                    "POI category": _POI_CAT[stype],
                    "city": city,
                    "district": f"{city} Center",
                    "geographical location latitude": lat0 + jitter_lat,
                    "geographical location longitude": lon0 + jitter_lon,
                    "timestamp": clock.isoformat(),
                    "caption": caption,
                }
            )
            labels.append(
                {"story_id": f"story{s}", "story_type": stype, "key_photo": "Y" if is_key else "-"}
            )
            clock += pd.Timedelta(
                seconds=int(round(gap_minutes * 60.0 * float(rng.uniform(0.6, 1.6))))
            )

        clock += pd.Timedelta(hours=float(rng.uniform(6, 72)))

    # Isolated noise photos between stories.
    for _ in range(isolated_noise):
        city = _CITIES[int(rng.integers(0, len(_CITIES)))]
        lat0, lon0 = _CITY_CENTER[city]
        rows.append(
            {
                "AOI": "Random",
                "AOI category": "poi area",
                "POI": "Street",
                "POI category": "street",
                "city": city,
                "district": f"{city} Outskirts",
                "geographical location latitude": lat0 + float(rng.normal(0, 0.01)),
                "geographical location longitude": lon0 + float(rng.normal(0, 0.01)),
                "timestamp": clock.isoformat(),
                "caption": f"random snapshot, taken with {_PHONE[0]} {_SETTINGS[0]}",
            }
        )
        labels.append({"story_id": "Noise", "story_type": "-", "key_photo": "-"})
        clock += pd.Timedelta(hours=float(rng.uniform(3, 48)))

    df = pd.DataFrame(rows)
    labels_df = pd.DataFrame(labels)
    df["event_id"] = [f"p{i:06d}" for i in range(len(df))]
    for col in ("story_id", "story_type", "key_photo"):
        df[col] = labels_df[col]

    # Shuffle rows: the pipeline must not depend on input order.
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def make_album_set(n_albums: int = 5, seed: int = 42, **kwargs) -> list[pd.DataFrame]:
    return [make_album(seed=seed + i, **kwargs) for i in range(n_albums)]
