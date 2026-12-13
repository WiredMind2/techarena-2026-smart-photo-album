"""Code embedded in the standalone candidate by build7.py."""

import re
import numpy as np
import pandas as pd
from solution_pipeline import parse_caption


# BEGIN EMBEDDED CODE
def photo_context(frame, cols, seconds, suffixes, album=0):
    """Only fields available to process_album. The input has already been sorted."""

    def strings(role, default=""):
        if role not in cols:
            return [default] * len(frame)
        return frame[cols[role]].fillna(default).astype(str).tolist()

    captions = strings("caption")
    parsed = [parse_caption(c) for c in captions]

    def location(c):
        scene = c.get("<SCENE>")
        return str(scene.get("location", "")) if isinstance(scene, dict) else ""

    d = pd.DataFrame(
        dict(
            album=album,
            title=[str(c.get("<TITLE>", "")) for c in parsed],
            gist=[str(c.get("<GIST>", "")) for c in parsed],
            loc=[location(c) for c in parsed],
            ts=seconds,
            POI=strings("poi", "-"),
            POI_cat=strings("poi_cat", "-"),
            Labels=strings("labels"),
            Caption=captions,
            timestamp=strings("timestamp"),
        )
    )
    d["text"] = (d.title + " " + d.gist).str.lower()
    d["var"] = d.gist.str.rsplit(", ", n=1).str[-1].isin(suffixes)
    d["temp"] = d["var"].mean() > 0.1
    d["unique"] = not d.temp.any() and d.title.nunique() > 0.6 * len(d)
    return d


def context_groups(d, base, model):
    return separate(
        d.title.tolist(),
        d.gist.tolist(),
        d["loc"].tolist(),
        d.ts.to_numpy(),
        d.POI.tolist(),
        d.POI_cat.tolist(),
        base,
        model["suffixes"],
        model["places"],
    )


def context_types(ctx, stories, prob, classes):
    d, model = ctx
    out = {}
    for (sid, idxs), row in zip(stories.items(), prob):
        first = idxs[0]
        place = model["places"].get(d["loc"].iat[first]) if d.temp.iat[first] else None
        if place:
            out[sid] = place
            continue
        g = d.iloc[idxs]
        out[sid] = str(
            adjust_type(
                dict(zip(classes, row)),
                g.title.tolist(),
                g.gist.tolist(),
                g.Labels.tolist(),
                g.POI_cat.tolist(),
                g.timestamp.iloc[0][5:10],
            )
        )
    return out


def separate(titles, gists, locations, secs, pois, cats, ids, suffixes, place_types):
    n = len(ids)
    if n < 8 or not np.isfinite(secs).all():
        return ids
    variant = [s.rsplit(", ", 1)[-1] in suffixes for s in gists]
    templated = sum(variant) > 0.1 * n
    unique = not templated and len(set(titles)) > 0.6 * n
    groups = []
    if templated:
        if sum(x in place_types for x in locations) < 0.75 * n:
            return ids
        by_place = {}
        for i, loc in enumerate(locations):
            if loc not in place_types:
                continue
            if loc not in by_place or secs[i] - secs[by_place[loc][-1]] > 2100:
                by_place[loc] = []
                groups.append(by_place[loc])
            by_place[loc].append(i)
        kept = []
        for b in groups:
            if len(b) < 6:
                continue
            scenes = []
            for j in b:
                if not scenes or not variant[j] or j != scenes[-1][-1] + 1:
                    scenes.append([])
                scenes[-1].append(j)
            sub = [
                j
                for scene in scenes
                if len(scene) > 2 or not all(ids[k] == "Noise" for k in scene)
                for j in scene
            ]
            kept.append(sub if len(sub) >= 7 else b)
        groups = kept
    else:
        food = {
            "RESTAURANT",
            "BAR",
            "CAFE",
            "PUB",
            "FOOD_HALL",
            "BISTRO",
            "PIZZERIA",
            "TAVERN",
            "BAKERY",
        }
        blocks = []
        for i in range(n):
            if ids[i] == "Noise":
                continue
            if not unique and (
                variant[i]
                or re.match(r"^<[^>]+>[a-z]", gists[i])
                or gists[i].startswith(
                    ("A close view of ", "A wide view of ", "The camera ")
                )
            ):
                continue
            cutoff = 3900 if unique else 1650
            if blocks:
                last = blocks[-1][-1]
                if unique and cats[last] == cats[i] and pois[last] == pois[i]:
                    cutoff = 7200
                if cats[last] in ("CAMPSITE", "CAMP_SITE") and pois[last] == pois[i]:
                    cutoff = 3900
            if not blocks or secs[i] - secs[last] > cutoff:
                blocks.append([])
            blocks[-1].append(i)
        for block in blocks:
            if len(block) < 6:
                continue
            eat = [j for j in block if cats[j] in food]
            rest = [j for j in block if cats[j] not in food]
            if (
                min(len(eat), len(rest)) >= 9
                and len(rest) >= 14
                and len(eat) <= 60
                and not any(cats[j] == "RESIDENTIAL" for j in rest)
            ):
                groups.extend([eat, rest])
            else:
                splits = [
                    j
                    for j in range(8, len(block) - 7)
                    if (
                        (
                            secs[block[j]] - secs[block[j - 1]]
                            >= (1800 if unique else 1250)
                            and cats[block[j]]
                            in ("BEACH", "SQUARE", "ISLAND", "MOUNTAIN_HUT")
                        )
                        or (
                            secs[block[j]] - secs[block[j - 1]] >= 900
                            and pois[block[j]] != pois[block[j - 1]]
                            and (
                                cats[block[j - 1]] in {"MUSEUM", "CHURCH", "UNIVERSITY"}
                                or "POOL" in cats[block[j]]
                            )
                        )
                    )
                ]
                if splits:
                    k = max(splits, key=lambda j: secs[block[j]] - secs[block[j - 1]])
                    groups.extend([block[:k], block[k:]])
                else:
                    groups.append(block)
    result = np.full(n, "Noise", dtype=object)
    for i, b in enumerate(sorted(groups, key=lambda g: g[0])):
        result[b] = "activity_" + str(i + 1)
    return result if groups else ids


def adjust_type(prob, titles, gists, labels, cats, date):
    # Combine the text classifier with independent evidence about duration and occasion.
    n = len(titles)
    body = " ".join(titles + gists).lower()
    p = dict(prob)

    def score(name, delta):
        if name in p:
            p[name] += delta

    if n >= 28 and (
        sum(c.startswith("SKI_") for c in cats) > n / 2
        or len(
            re.findall(r"\b(?:skis?|skiing|skier|skiers|snowboard\w*|piste)\b", body)
        )
        >= 4
    ):
        score("Skiing", 1.1)
    if n < 28:
        score("Beach Outing", -0.9)
        score("Mountain Hiking", -1.3)
        score("Birthday Party", -1.0)
        score("Amusement Park", -1.0)
        score("Exhibition / Museum Visit", -0.8)
        if n < 20:
            score("Traditional Festival Celebration", -0.7)
    if n >= 46:
        score("Swimming", -1.8)
        if n >= 50:
            score("Dining Out", -1.5)
    if n >= 32 and (
        date in ("12-24", "12-25", "12-31", "01-01", "08-15")
        or re.search(
            r"\b(?:christmas|new year|easter|midsummer|carnival|procession|parade|lantern festival|nativity|bonfire night|epiphany|assumption day|summer solstice)\b",
            body,
        )
    ):
        score("Traditional Festival Celebration", 1.05)
        if date in ("12-24", "12-25", "12-31", "01-01", "08-15") and (
            labels.count("gathering") >= 5 or "festival" in labels
        ):
            score("Traditional Festival Celebration", 1.8)
    if n >= 30 and (
        labels.count("graduation") >= 2
        or re.search(r"\b(?:diplomas?|graduating|graduation|mortarboards?)\b", body)
    ):
        score("Graduation Ceremony", 1.3)
    if (
        n >= 30
        and n <= 65
        and ("WINERY" in cats or "VINEYARD" in cats)
        and ("tasting" in body)
    ):
        score("Dining Out", 0.75)
    if (
        n >= 30
        and any(
            c in ("TABLAO", "DANCE_STUDIO", "FLAMENCO_VENUE", "DANCE_HALL")
            for c in cats
        )
        and labels.count("performance") > 0.35 * n
        and len(re.findall(r"\bdanc(?:er|ers|e|ing)\b", body)) > 8
    ):
        score("Dance Activity", 1.45)
    if (
        n >= 35
        and n <= 85
        and len(
            re.findall(
                r"\b(?:hike|hikers?|hiking|trail|climbing|trek|walkers?)\b", body
            )
        )
        >= 5
    ):
        score("Mountain Hiking", 0.65)
    if (
        max(p, key=p.get) == "Exhibition / Museum Visit"
        and n >= 30
        and p.get("Traditional Festival Celebration", -99) > max(p.values()) - 0.8
    ):
        # Public performances, parades and readings also happen at heritage sites.
        if (
            re.search(
                r"\b(?:festival|festivities|celebration|choir|costumes?|pageant|parade|street fair|folk dance|procession|public reading)\b",
                body,
            )
            or labels.count("performance") >= 4
            or (n >= 52 and "crowd" in body and "reading" in body)
        ):
            score("Traditional Festival Celebration", 0.65)
    if (
        n >= 40
        and max(p, key=p.get) in {"Traditional Festival Celebration", "Dance Activity"}
        and "laurel" in body
        and "wreath" in body
        and not re.search(r"\b(?:memorial|remembrance|cemetery)\b", body)
    ):
        score("Graduation Ceremony", 2.25)
    if (
        n >= 30
        and max(p, key=p.get) == "Mountain Hiking"
        and re.search(r"\b(?:coast|sea|ocean|seaside|seashore)\b", body)
        and re.search(r"\b(?:shore|waves|surf|beach|tide)\b", body)
        and not re.search(r"\b(?:mountain|peak|summit|hiking|trail)\b", body)
    ):
        score("Beach Outing", 0.7)
    if (
        n >= 35
        and max(p, key=p.get) == "Exhibition / Museum Visit"
        and cats.count("MUSEUM") < n / 2
        and re.search(r"\b(?:climb|climbing|ascent|uphill|downhill)\b", body)
        and re.search(r"\b(?:hill|hillside|footpath|path|ridge|valley)\b", body)
    ):
        if "Mountain Hiking" in prob:
            p["Mountain Hiking"] = max(
                p["Mountain Hiking"], prob["Mountain Hiking"] + 0.65
            )
    # Some occasions have a distinctive group of labels independent of venue.
    if labels.count("birthday") >= 5 and n >= 22:
        score("Birthday Party", 1.6)
    if labels.count("graduation") >= 6:
        score("Graduation Ceremony", 1.0)
    if labels.count("wedding") >= 30:
        score("Wedding Ceremony", 1.2)
    if (
        labels.count("festival") >= 6
        and max(p, key=p.get) == "Exhibition / Museum Visit"
    ):
        score("Traditional Festival Celebration", 1.2)
    if (
        n >= 25
        and cats.count("CAMPSITE") > 0.5 * n
        and re.search(r"\b(?:tents?|sleeping bag|campfire|campsite)\b", body)
    ):
        score("Camping", 1.65)
    if (
        n >= 30
        and labels.count("sports") > 0.2 * n
        and re.search(
            r"\b(?:run(?:ning|ners?)?|marathon|start line|finish line|bib numbers?)\b",
            body,
        )
    ):
        score("Outdoor Running", 1.25)
    if (
        n >= 30
        and labels.count("performance") > 0.2 * n
        and re.search(
            r"\b(?:encore|singer|concert|guitarist|drummer|bassist|orchestra)\b", body
        )
    ):
        score("Concert / Live Show", 0.6)
    if (
        n < 40
        and labels.count("sports") >= 4
        and re.search(r"\b(?:rowing|oars?|swim(?:ming|mers?)?|canoes?|kayaks?)\b", body)
    ):
        score("Swimming", 0.9)
    if (
        n >= 28
        and re.search(r"\b(?:christmas|new year's eve|new year's day|easter)\b", body)
        and not labels.count("birthday")
        and ("RESIDENTIAL" in cats or "festival" in labels)
    ):
        score("Traditional Festival Celebration", 1.3)
    return max(p, key=p.get)


def scene_pool(d, weights):
    """Within a scene the latest tied photo wins. Between scenes, prefer the earlier one."""
    sid = d.groupby(["album", "story"]).ngroup()
    same = d["var"].where(d.temp, d.title.eq(d.title.shift()) | d.ts.diff().lt(46))
    g = (sid.ne(sid.shift()) | ~same).cumsum()
    later = g.eq(g.shift())
    s = (
        np.array(
            [sum(w for term, w in weights.items() if term in text) for text in d.text]
        )
        + 0.5 * later
    )
    t = d.assign(
        id7=sid,
        score7=s,
        gr=g,
        off=d.groupby(g).cumcount(),
        mlen=g.groupby(g).transform("size"),
        length=d.groupby(sid).album.transform("size"),
        index7=d.groupby(sid).cumcount(),
        idx=np.arange(len(d)),
    )
    t = t[(t.story != "Noise") & ~t.unique].copy()
    t = (
        t.sort_values(["score7", "idx"], ascending=False)
        .drop_duplicates("gr")
        .sort_values(["id7", "score7", "idx"], ascending=[True, False, True])
    )
    t["allr"] = t.groupby("id7").cumcount()
    t = t.drop_duplicates(["id7", "title"])
    t["rank7"] = t.groupby("id7").cumcount()
    t["size7"] = t.groupby("id7").title.transform("size")
    t["goal7"] = np.round(t.length / 10).clip(1, 15)
    return t


def highlighted(d, ids, model):
    d = d.assign(story=ids)
    flags = np.full(len(d), "-", dtype=object)
    if not d.story.ne("Noise").any():
        return flags
    if d.unique.all() and model.get("burst") is not None:
        features, scene, story, _ = burst_features(d, 12)
        scores = model["burst"].predict_proba(features)[:, 1]
        t = pd.DataFrame({"scene": scene, "story": story, "score": scores})
        t = t.sort_values("score", ascending=False, kind="stable").drop_duplicates(
            "scene"
        )
        rank = t.groupby("story").cumcount()
        keep = (rank == 0) | ((t.score >= 0.17) & (rank < 15))
    else:
        t = scene_pool(d.assign(unique=False), model["weights"])
        keep = t.rank7 < np.minimum(t.goal7, 3)
        later = (t.rank7 >= 3) & (t.goal7 > 3)
        if later.any():
            X = scene_features(t)
            keep.loc[later] = model["layer"].predict_proba(X[later])[:, 1] >= 0.42
    flags[t.index[keep]] = "Y"
    return flags


def attrs(txt):
    keys = [
        "human",
        "man person people family friends crowd group couple bride child guest",
        "man person people family friends crowd group couple bride child guest brother groom together visitors walk girl boy selfie",
        "man people crowd group guest",
        "human person people",
        "human portrait",
        "human group family selfie smile",
        "man woman boy girl family group people selfie crowd couple guest child kids smile human together friend walk bride player team audience visitors",
        "people group humans crowd guest friends band together family audience guests people clapping team",
        "selfie portrait smile laughing pose man woman person face",
        "selfie",
        "food table plate drink restaurant dinner meal eat dish glass bottle cafe cake",
        "food",
        "table plate dish restaurant eating food drinks cake pizza wine lunch coffee glasses bread glass tea tray",
        "sign ticket label document menu receipt bill map guide card poster photo screen printed",
        "document",
        "view portrait landscape panorama",
        "view scenery sky beach landscape panorama mountain path",
        "view",
        "scenery",
        "sunset summit sky scenery mountain landscape panorama tree field road outdoor river beach lake sea",
        "animal dog cat bird",
        "architecture building landmark artwork",
        "portrait smile smiling selfie",
        "party group family crowd sunset toast fireworks friends cake ceremony band",
        "people person woman man group",
        "hand thumb tilted blurred grainy out_of_focus",
        "room gallery",
        "stage crowd guest dancer wedding ceremony group",
        "smile smiling laughing",
        "pose group together",
        "food cake candles",
        "screen sign receipt ticket menu",
        "glass table door wall floor chair bottle",
        "landscape portrait",
    ]
    return np.asarray(
        [any(w.replace("_", " ") in txt for w in k.split()) for k in keys], int
    )


def scene_features(t):
    """Compare candidate cues to the higher-ranked scenes and to the top three."""
    r = t.rank7.values
    n = t.length.values
    k = t.goal7.values
    s = t.score7.values
    feat = np.column_stack(
        [
            s,
            r,
            k,
            r - k,
            t.temp,
            t.size7,
            t.index7,
            t.index7 / n,
            n,
            t.off,
            t.mlen,
            t.off.eq(0),
            t.off + 1 == t.mlen,
            t.off / t.mlen,
            t.title.str.len(),
            t.text.str.len(),
            t.allr - r,
            t["var"],
        ]
    )
    A = np.array([attrs(v) for v in t.text])
    B = np.array([attrs(re.sub(r"</?\w+>", " ", v)) for v in t.text])
    C = np.array([attrs(v.lower()) for v in t.title])
    tag = t.gist.str.extract(r"<(\w+?)\d+>", expand=False)
    U = np.stack(
        [
            tag.eq(a).fillna(False)
            for a in [
                "Human",
                "Humans",
                "Food",
                "Scenery",
                "Artwork",
                "Goods",
                "Document",
                "Architecture",
                "Plant",
            ]
        ],
        axis=1,
    ).astype(int)
    G = np.column_stack(
        [
            A,
            B[:, [1, 2, 3, 4, 7, 8, 9, 11, 14, 17]],
            C[:, [1, 2, 3, 7, 8, 9, 11, 14, 17, 18]],
            U,
        ]
    )
    pcols = np.array(
        [
            0,
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            9,
            11,
            12,
            14,
            15,
            17,
            18,
            19,
            20,
            21,
            22,
            23,
            24,
            25,
            26,
            27,
            30,
            35,
            36,
            37,
        ]
    )
    X = G[:, pcols]

    def cumulative(a):
        y = np.cumsum(a, axis=0) - a
        return y - y[np.arange(len(t)) - r]

    seen = cumulative(X)
    x0 = np.arange(len(t)) - r
    at_top = seen[np.minimum(x0 + 3, x0 + t.size7.values - 1)]

    def similar(count, num):
        return np.where(X, count, num[:, None] - count)

    def state(count, num):
        sim = similar(count, num)
        return np.column_stack([sim, num, sim.max(axis=1), sim.min(axis=1)])

    feat = np.column_stack(
        [
            feat,
            G,
            state(seen, r),
            state(at_top, np.minimum(t.size7.values - 1, 3)),
            s[x0],
            s[np.minimum(x0 + 2, x0 + t.size7.values - 1)],
            t.mlen.values[x0],
        ]
    )
    return np.column_stack([feat, subject_context(t)])


def burst_features(t, gap):
    """Features for albums where titles do not identify repeated shots."""
    u = t[t.story.ne("Noise")].copy()
    human = u.text.str.contains("<human")
    s = u.groupby(["album", "story"]).ngroup()
    g = (s.ne(s.shift()) | ((u.ts.diff() > gap) & u.title.ne(u.title.shift()))).cumsum()
    R = g.groupby(g).cumcount()
    J = g.groupby(g).cumcount(ascending=False)
    m = u.groupby(s).story.transform("size")
    pos = u.groupby(s).cumcount() / m
    fields = {
        "first": R == 0,
        "last": J == 0,
        "R": np.log1p(R),
        "J": np.log1p(J),
        "m": np.log(R + J + 1),
        "pos": pos,
        "deviate": abs(pos - 0.5),
        "human": human,
        "portrait": u.Labels.eq("portrait"),
        "n": m,
        "any": u.gist.str.count("<Human"),
        "clen": u.Caption.str.len(),
        "glen": u.gist.str.len(),
        "named": u.gist.str.count("</"),
        "tlen": u.title.str.len(),
    }
    txt = u.text
    rex = {
        "bad": "blur|tilt|thumb|closed|obscur|cut off|block|out of focus|overexpos|underexpos|half.out|off.centre|partly|in the way|mid.blink|blinking|cropp|back of|shadow|obstruct|covers|out of frame|shake|dark frame",
        "minor": "close|nearer|zoom|detail|wide|farther|closer|view|above|below|side|cropp|behind|angle|mid-|chin|back|mostly|top of|just|low shot|partly",
        "face": "smil|laugh|grin|happy|delight|beaming|joy|cheer|excit|elated",
        "pose": "selfie|pos(?:e|ing)|look.*camera|fac.*camera|look.*lens|photograph|for a photo|portrait|looking up",
        "key": "summit|sunset|panorama|fireworks|rings|kiss|crowd|dance|candle|cake|toast|medal|stage|trophy|celebrat|jump|couple|hug|sunrise|victory|diploma|bride|winner",
        "group": "group|together|friends|family|people|<humans|classmate|colleagues",
        "object": "empty|document|bill|ticket|label|poster|screen|phone|floor|chair|receipt|door|sign|map|menu|queue|bench|wall|table|entrance|app ",
        "self": "selfie",
        "friend": "friend|family|couple|together",
        "mid": "caught|moving|stepping|hand|point|rais|holding|arm|carrying|flash|lift|high.fiv|card|runn",
    }
    for k, r in rex.items():
        fields[k] = txt.str.contains(r, regex=True)
        fields["t" + k] = u.title.str.lower().str.contains(r, regex=True)
    fields["anyface"] = u.Caption.str.lower().str.contains(rex["face"])
    fields["firstneg"] = pos == 0
    return pd.DataFrame(fields).astype(float), g, s, m


def subject_context(t):
    """Repeated entities and physical spacing of the leading scenes."""
    r = t.rank7.to_numpy()
    k = t.goal7.to_numpy()
    s = t.score7.to_numpy()
    x0 = np.arange(len(t)) - r
    tag = t.gist.str.extract(r"<(\w+?)\d+>", expand=False).fillna("-")
    names = [
        "human",
        "group people",
        "woman man person friend family crowd people group child smile couple kid girl boy bride husband guest selfie",
        "human crowd",
        "man crowd",
        "group selfie friends family people crowd guests",
        "smil laugh group together family pose friend couple",
        "selfie",
        "document",
        "ticket receipt sign label screen poster wall map guide menu bill phone",
        "view",
        "sunset sky hill sea beach tree path view",
        "band dancer stage crowd music ceremony",
        "human person portrait selfie",
        "guests",
        "smil",
        "second",
        "the subject",
    ]
    words = [name.split() for name in names]
    A = np.array(
        [[any(w in text for w in role) for role in words] for text in t.text], int
    )

    def csum(a):
        y = a.cumsum(0) - a
        return y - y[x0]

    def stats(x):
        p = csum(x)
        return np.c_[x, p, p[np.minimum(x0 + t.size7.values - 1, x0 + 3)]]

    def same(a):
        u = pd.DataFrame({"a": a.values, "g": t.id7.values, "r": r})
        return np.c_[
            u.groupby(["g", "a"]).cumcount(),
            u.groupby(["g", "a"]).r.transform("size"),
            (u.r < 3).groupby([u.g, u.a]).transform("sum"),
        ]

    pos = np.column_stack([t.index7, t.ts, t.off, t.mlen, s])
    pp = same(tag)
    for ar in [
        t.Labels,
        t.POI,
        t.title.str.lower().str.replace(
            "^(?:second shot|wider view|close view|tilted view|blurred view) of ",
            "",
            regex=True,
        ),
        t.gist.str.extract(r"<\w+?\d+>([^<>]+)</", expand=False).fillna("-"),
    ]:
        pp = np.column_stack([pp, same(ar)])
    diff = np.abs(
        pos[:, None, :] - pos[x0[:, None] + np.minimum(np.arange(3), r[:, None])]
    )
    mat = np.c_[
        pp,
        diff.min(1),
        diff.max(1),
        diff.mean(1),
        np.abs(pos - pos[np.maximum(x0, np.arange(len(t)) - 1)]),
        t.gist.str.count("</"),
        t.gist.str.count("<Human"),
        s - s[x0],
        s - s[np.maximum(x0, np.arange(len(t)) - 1)],
        t.size7 - k,
        t.size7 - r,
    ]
    Y = np.c_[A, (tag == "Human"), (tag == "Humans")]
    return np.c_[mat, stats(Y)]
