"""Estimate how much of a candidate's subject was covered by earlier highlights."""

import numpy as np

from hunt_out.conditional13 import marginal_choices
from hunt_out.relation12 import earlier_scenes, relation_features
from hunt_out.serving7 import scene_pool


def train_topics(data, weights, seeds=range(4), checkpoints=(44, 65, 95)):
    """Fit latent subject distributions using only the training albums."""
    import torch
    from torch import nn
    from torch.nn import functional as F

    t = scene_pool(data, weights)
    t = t[t.goal7 > 3].copy()
    if not t.rank7.ge(3).any():
        return []
    i, prev, mask = earlier_scenes(t)
    features = torch.from_numpy(topic_features(t))
    y = torch.tensor(t.key.to_numpy(), dtype=torch.float32)
    history = torch.from_numpy(mask)
    selected = y[prev] * history
    total = t.groupby("id7").key.transform("sum").to_numpy()[i]
    minimum = np.ceil(t.length.to_numpy()[i] / 20)
    count = selected.sum(1)
    # Once the quota has been filled the remaining labels say nothing about
    # repetition. A story at its minimum may also include forced selections.
    active = (count >= 3) & (count < torch.tensor(t.goal7.to_numpy()[i]))
    if not active.any():
        return []
    sample_weight = active.float() * (
        1.0 - 0.65 * torch.tensor(total <= minimum).float()
    )

    def train_one(seed):
        torch.manual_seed(seed)
        model = nn.Sequential(
            nn.Linear(features.shape[1], 32),
            nn.SiLU(),
            nn.Dropout(0.20),
            nn.Linear(32, 8),
            nn.Softmax(1),
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.014, weight_decay=0.3)
        snapshots = []
        for epoch in range(1, max(checkpoints) + 1):
            optimizer.zero_grad()
            topics = model(features)
            overlap = (topics[i, None] * topics[prev]).sum(2)

            def loss(past, overlap=overlap):
                logits = (2.5 - (overlap * past).sum(1)) * 4
                terms = F.binary_cross_entropy_with_logits(
                    logits, y[i], reduction="none"
                )
                return (sample_weight * terms).sum() / sample_weight.sum()

            # The second term also compares with rejected predecessors to
            # reduce dependence on exact choices earlier in the sequence.
            objective = 0.70 * loss(selected) + 0.30 * loss(history)
            objective.backward()
            optimizer.step()
            if epoch in checkpoints:
                snapshots.append(
                    tuple(
                        (
                            layer.weight.detach().numpy().T.copy(),
                            layer.bias.detach().numpy().copy(),
                        )
                        for layer in model
                        if isinstance(layer, nn.Linear)
                    )
                )
        model.eval()
        with torch.no_grad():
            truth = model(features).numpy()
            np.testing.assert_allclose(
                topic_distribution(features.numpy(), snapshots[-1]),
                truth,
                atol=1e-5,
                rtol=1e-5,
            )
        return snapshots

    n = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            return [net for seed in seeds for net in train_one(seed)]
    finally:
        torch.set_num_threads(n)


# BEGIN EMBEDDED CODE
def topic_features(t):
    """Compare subject cues in prose alone and in prose with entity markup."""
    txt = t.text.str.lower()
    pure = txt.str.replace(r"<[^>]+>", " ", regex=True)
    pats = [
        r"\b(?:man|woman|boy|girl|person|child|people|men|women|kids?|family|crowd|guests?|group|friends?)\b|portrait|selfie|together|hug|laugh|smil",
        r"people|person|woman|\bman\b|crowd|guest|family|friends|group|selfie|portrait|smil|laugh|together",
        r"crowd|guest|family|friends|group|selfie|portrait|smil|laugh|hug|together|people|person|woman|\bman\b",
        r"(?:people|guest|woman|girl|group|selfie|friends|family|portrait|smile|together|crowd|person)|\bman\b",
        r"woman|man|person|girl|boy|crowd|group|people|portrait|selfie|guests|team",
        r"selfie|friends|family|group|portrait|photo|hug|pose|laugh|smil|together|person|woman|\bman\b",
        r"woman|man|person|group|people|crowd|family|friend|selfie|portrait|human|couple|guest",
        r"group|people|crowd|guests|family|friends|selfie|portrait|smiling|laughing|hug|together|frame",
        r"selfie|portrait|group|crowd|friends|family|people|person|couple|guest|team|child|woman|\bman\b",
        r"group|people|crowd|guests|family|friends|hug|together",
        r"group|portrait|people|person|woman|friends|selfie|family|crowd|\bman\b",
        r"selfie|portrait|family|friends|group|smile|laughing|together|pose",
        r"dance|run|climb|jump|swim|play|race|walk|ski|cycle|ride",
        r"run|walk|jump|climb|swim|play|ski|cycling|running|walking|dancing|riding|playing|throwing",
        r"jump|climb|run|swing|bike|ride|ski|swim|walk|dance|running|cycling|playing|performance|singer|band",
        r"walking|dancing|running|riding|jumping|climbing|playing|skiing|ball|track|action",
        r"plate|cup|drink|food|glass|bottle|cake|meal|dessert|dish|wine|toast|dinner|coffee",
        r"sky|landscape|horizon|river|beach|mountain|lake|sea|forest|panorama|sunset|city|sunrise",
        r"sky|mountain|landscape|lake|panorama|beach|coast|sunset|sunrise|river|summit",
        r"landscape|sky|sunset|sunrise|view|mountain|water|sea|river|lake|panorama",
        r"view|scenery|landscape|sunset|sky|sunrise|sea|mountain|beach|water|lake|forest|river",
        r"view|sky|landscape|panorama|sunset|mountain|summit",
        r"crowd|group|family|friends|people|woman|person|guests|selfie|portrait|hug|smil|laugh|together",
        r"camera|frame|photograph|photo|portrait|selfie|hand|face|focus",
        r"zoom|closer|wider|tilt|blur|thumb|closed|detail|camera|frame|face|shot",
        r"ticket|map|menu|sign|phone|screen|bill|receipt|programme|poster|document|notice|paper|label",
        r"first|sunset|summit|firework|cake|toast|dance|hug|kiss|champagne|ceremony|diploma|wedding|medal|trophy|graduate|bride|groom|couple|rings",
        r"food|drink|plate|meal|cake|toast|table|glass|bar|dish|cup|bottle|wine|restaurant",
        r"people|person|woman|\bman\b|crowd|group|guests|family|friends|selfie|portrait|together|hug|team",
        r"people|person|woman|\bman\b|crowd|group|guests|family|friends|selfie|portrait",
        r"person|people|face|woman|man|boy|girl|crowd|guests|friends|family|together|group|portrait|selfie",
        r"stage|crowd|dancer|band|show|singer|guitar|concert|player|sport|run|dance|climb|jump|play|swim|wave|winner",
        r"run|danc|jump|walk|play|rid|kick|throw|slide|ski|surf|swim|race|cycl|climb|ball|action|movement",
    ]
    words = [
        "smiling",
        "laughing",
        "camera",
        "together",
        "hand",
        "group",
        "woman",
        "people",
        "person",
        "girl",
        "race",
        "run",
        "play",
        "couple",
        "climb",
        "cake",
        "action",
        "family",
        "party",
        "running",
        "walking",
        "dancing",
        "crowd",
        "stage",
        "hug",
        "selfie",
        "portrait",
        "man",
        "guest",
        "guests",
        "friends",
        "friend",
        "smile",
        "laugh",
        "face",
        "boy",
        "team",
        "child",
        "pose",
        "bridge",
        "lane",
        "sky",
        "mount",
        "flower",
        "shot",
        "celebrat",
        "food",
        "dancer",
        "bike",
        "jump",
        "beach",
        "horizon",
        "landscape",
        "summit",
        "mountain",
        "river",
        "lake",
        "award",
        "huge",
        "detail",
        "show",
        "music",
        "drink",
        "tilt",
        "winner",
        "ceremony",
        "bride",
        "sunset",
        "cheer",
        "performance",
        "visitor",
        "swim",
        "trophy",
        "wedding",
        "ball",
        "players",
        "band",
        "singer",
        "photograph",
        "photo",
        "trees",
    ]
    groups = np.column_stack([s.str.contains(p) for s in (txt, pure) for p in pats])
    terms = np.column_stack([pure.str.contains(p, regex=False) for p in words])
    people = np.column_stack(
        [txt.str.contains(w) for w in [r"\bman\b", r" man ", r"\bmen\b", r"\bwoman\b"]]
    )
    return np.column_stack((relation_features(t), groups, terms, people)).astype(
        np.float32
    )


def topic_distribution(features, parameters):
    (w, b), (w2, b2) = parameters
    z = features @ w + b
    logits = (z / (1 + np.exp(-np.clip(z, -40, 40)))) @ w2 + b2
    prob = np.exp(logits - logits.max(1, keepdims=True))
    return prob / prob.sum(1, keepdims=True)


def topic_choices(t, ensemble):
    """Marginalize over possible selections, comparing with at most 14 predecessors."""
    rows, prior, _ = earlier_scenes(t)
    features = topic_features(t)
    prob = np.zeros(len(rows))
    for net in ensemble:
        topics = topic_distribution(features, net)
        overlap = (topics[rows, None] * topics[prior]).sum(2)

        def probability(i, past, overlap=overlap):
            count = (overlap[i] * past).sum(1)
            return 1 / (1 + np.exp(np.clip(4 * (count - 2.5), -40, 40)))

        prob += marginal_choices(t, rows, probability, width=8)
    return prob / len(ensemble)
