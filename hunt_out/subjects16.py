"""Learn how many previous highlights cover each subject in a story."""

import numpy as np

from hunt_out.serving7 import scene_pool
from hunt_out.topics14 import topic_features


def train_subjects(data, weights):
    """Train on the same ranked scene pool used by the standalone selector."""
    t = scene_pool(data, weights)
    return fit_subjects(t[t.goal7 > 3])


def fit_subjects(t, checkpoints=(32, 52, 72)):
    """Learn conditional decisions with and without observing earlier choices."""
    if not t.rank7.ge(3).any():
        return []
    import torch
    from torch import nn

    def tensor(x):
        return torch.as_tensor(np.asarray(x, dtype=np.float32))

    features, priors = subject_inputs(t)
    x = tensor(features)
    target = t.key.to_numpy(dtype=float)
    total = t.groupby("id7").key.transform("sum").to_numpy()
    previous = t.groupby("id7").key.cumsum().to_numpy() - target
    # Selections required by the minimum count carry less subject information.
    w = np.where(total > np.ceil(t.length.to_numpy() / 20), 1.0, 0.25)
    w *= (previous >= 3) & (previous < t.goal7.to_numpy()) & (t.score7.to_numpy() >= -1)
    if not w.any():
        return []
    start = np.flatnonzero(t.rank7.to_numpy() == 0)
    sizes = t.size7.to_numpy()[start]
    start = start[np.argsort(-sizes, kind="stable")]
    steps = []
    for j in range(min(int(sizes.max()), 22)):
        rows = start[: (sizes > j).sum()] + j
        steps.append((rows, tensor(target[rows, None]), tensor(w[rows])))
    closed, dest = subject_states()
    # The small error rate gives unexpected labels nonzero likelihood.
    accept = tensor(~closed) * 0.94 + 0.03
    dest = torch.from_numpy(dest.T.flatten())
    initial = torch.zeros((len(start), len(closed)))
    initial[:, 0] = 1

    def objective(probs, observed):
        belief = initial
        loss = 0.0
        for rows, truth, weight in steps:
            p = probs[rows]
            prior = belief[: len(rows)]
            move = prior[:, None, :] * (p[:, :, None] * accept.T)
            yes = torch.zeros_like(prior).scatter_add_(
                1, dest.expand(len(rows), -1), move.flatten(1)
            )
            no = prior * (p @ (1 - accept.T))
            matched = yes * truth + no * (1 - truth)
            norm = matched.sum(1, keepdim=True).clamp(min=1e-8)
            loss = loss - (weight * norm[:, 0].log()).sum()
            belief = observed * (matched / norm) + (1 - observed) * (yes + no)
        return loss / float(w.sum())

    def fit_one(kind, observed):
        torch.manual_seed(82)
        bias = tensor(priors[kind]) * 1.7
        net = nn.Sequential(
            nn.Linear(x.shape[1], 32), nn.SiLU(), nn.Dropout(0.2), nn.Linear(32, 4)
        )
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.016, weight_decay=0.32)
        nets = []
        for step in range(1, max(checkpoints) + 1):
            optimizer.zero_grad()
            loss = objective((net(x) + bias).softmax(1), observed)
            loss.backward()
            optimizer.step()
            if step in checkpoints:
                layers = tuple(
                    (
                        layer.weight.detach().numpy().T.copy(),
                        layer.bias.detach().numpy().copy(),
                    )
                    for layer in (net[0], net[3])
                )
                nets.append((kind, layers))
        net.eval()
        with torch.no_grad():
            np.testing.assert_allclose(
                subject_distribution(features, priors[kind], layers),
                (net(x) + bias).softmax(1).numpy(),
                rtol=1e-5,
                atol=1e-5,
            )
        return nets

    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            return [
                net
                for kind, observed in ((0, 1.0), (1, 1.0), (0, 0.0), (1, 0.65))
                for net in fit_one(kind, observed)
            ]
    finally:
        torch.set_num_threads(threads)


# BEGIN EMBEDDED CODE
def subject_inputs(t):
    """Give the network two starting vocabularies it can override with context."""
    patterns = [
        r"group|selfie|friends|family|crowd|portrait|together|laughing|smiling|guests|hug",
        r"person|woman|people|\bman\b",
        r"run|walk|jump|climb|play|ski|cycl|swim|ridin|danc|swing|race|throw|kick",
        r"beach|sky|landscape|mountain|lake|sunset|river|horizon|panorama|forest",
        r"wine|drink|cake|plate|glass|meal|dish|food|bottle|coffee|table",
        r"screen|label|bill|document|ticket|map|programme|poster|menu|sign",
        r"stage|guitar|performance|music|show|concert|singer|band|microphone|perform",
        r"human|people|person|woman|man|group|guest|family|friends|crowd|laugh|smil|selfie|portrait|hug",
        r"person|woman|man|group|people|family|friends|crowd|laugh|smil|selfie|portrait|hug|guest",
        r"boy|girl|men|women|children|child|couple|face|player|team|athlete|group",
        r"beach|mountain|landscape|sunset|panorama|lake|horizon|sky",
        r"person|woman|man|people|guest|family|group|friends|selfie|portrait|crowd|together|laughing|hug",
        r"plate|food|meal|coffee|glass|bottle|dish|drink|cup|table",
    ]
    text = t.text.str.lower()
    plain = text.str.replace(r"<[^>]+>", " ", regex=True)
    signals = np.column_stack(
        [
            s.str.contains(p)
            for s in (plain, text, t.title.str.lower())
            for p in patterns
        ]
    ).astype(np.float32)
    people, person, motion, outdoors = signals[:, :4].T
    sky, social, food = signals[:, 10:13].T
    broad = np.column_stack(
        (np.full_like(sky, 0.85), 1.8 * people + 1.4 * person, 1.7 * sky, 1.5 * motion)
    )
    narrow = np.column_stack(
        (
            np.full_like(sky, 0.81),
            1.55 * social,
            1.4 * sky + 0.25 * outdoors,
            1.15 * motion + 0.8 * food,
        )
    )
    return np.column_stack((topic_features(t), signals)), (broad, narrow)


def subject_distribution(features, bias, layers):
    (w, b), (v, c) = layers
    z = features @ w + b
    logits = (z / (1 + np.exp(-np.clip(z, -40, 40)))) @ v + c + 1.7 * bias
    p = np.exp(logits - logits.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def subject_states():
    """The first three subjects have counts 0..3. The fourth allows new subjects."""
    ids = np.arange(64)
    counts = np.stack(np.unravel_index(ids, (4, 4, 4)), axis=1)
    closed = np.column_stack((counts == 3, np.zeros(len(ids), dtype=bool)))
    dest = ids[:, None] + (~closed) * np.array([16, 4, 1, 0])
    return closed, dest


def subject_marginals(t, probabilities):
    """Sum over subject assignments, retiring each path at its story's quota."""
    closed, dest = subject_states()
    starts = np.flatnonzero((t.rank7.to_numpy() == 0) & (t.size7.to_numpy() > 3))
    sizes = t.size7.to_numpy()[starts]
    order = np.argsort(-sizes, kind="stable")
    starts, sizes = starts[order], sizes[order]
    goals = t.goal7.to_numpy()[starts].astype(int)
    out = np.zeros(len(t))
    # Per story, track 64 subject states and at most 15 chosen highlights.
    mass = np.zeros((len(starts), 64, 16))
    mass[:, 0, 0] = 1
    closed_float = closed.T.astype(float)
    for j in range(min(int(sizes.max(initial=0)), 36)):
        n = (sizes > j).sum()
        mass = mass[:n]
        rows = starts[:n] + j
        p = probabilities[rows]
        skip = p @ closed_float
        out[rows] = np.einsum("ijk,ij->i", mass, 1 - skip)
        updated = mass * skip[:, :, None]
        for k in range(4):
            available = ~closed[:, k]
            updated[:, dest[available, k], 1:] += (
                mass[:, available, :-1] * p[:, k, None, None]
            )
        updated[np.arange(n), :, goals[:n]] = 0
        mass = updated
    return out


def subject_choices(t, nets):
    features, priors = subject_inputs(t)
    result = np.zeros(len(t))
    for kind, layers in nets:
        p = subject_distribution(features, priors[kind], layers)
        result += subject_marginals(t, p)
    return result[t.rank7.to_numpy() >= 3] / len(nets)
