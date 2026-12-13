"""Train a neural comparison on fold-local candidates, export only NumPy arrays."""

import numpy as np

from hunt_out.conditional13 import conditional_head
from hunt_out.relation12 import (
    compare_scenes,
    earlier_scenes,
    relation_features,
    relation_position,
)
from hunt_out.serving7 import scene_pool


def train_relations(
    data, weights, seeds=range(4), checkpoints=(40, 55, 70, 90), *, conditional=False
):
    import torch
    from torch import nn
    from torch.nn import functional as F

    t = scene_pool(data, weights)
    t = t[t.goal7 > 3].copy()
    if not t.rank7.ge(3).any():
        return []
    # The helper target uses the training labels of preceding scenes. At
    # inference the network sees just their content, order and burst statistics.
    prev = t.groupby("id7").key.cumsum() - t.key.astype(int)
    i, refs, active = earlier_scenes(t)
    x = torch.from_numpy(relation_features(t))
    aux = torch.from_numpy(relation_position(t)[i])
    y = torch.tensor(t.key.to_numpy(), dtype=torch.float32)
    valid = torch.tensor(((prev >= 3) & (prev < t.goal7)).to_numpy()[i])
    ii = torch.from_numpy(i)
    prior = torch.from_numpy(refs)
    mask = torch.from_numpy(active)
    accepted = y[prior] * mask
    if conditional:
        train_rows = torch.tensor(((prev >= 2) & (prev < t.goal7)).to_numpy()[i])
        if not train_rows.any():
            return []
        mass = accepted.sum(1)
        ranks = torch.tensor(t.rank7.to_numpy()[i], dtype=torch.float32)
        goals = torch.tensor(t.goal7.to_numpy()[i], dtype=torch.float32)
        minimum = torch.tensor(
            np.ceil(t.length.to_numpy()[i] / 20), dtype=torch.float32
        )

    def layers(block):
        return tuple(
            (layer.weight.detach().numpy().T.copy(), layer.bias.detach().numpy().copy())
            for layer in block
            if isinstance(layer, nn.Linear)
        )

    def fit_one(seed):
        torch.manual_seed(seed)
        width = 32 if conditional else 24
        encoder = nn.Sequential(
            nn.Linear(x.shape[1], width),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(width, 16),
        )
        pair = nn.Sequential(nn.Linear(48, 24), nn.SiLU(), nn.Linear(24, 12))
        head = nn.Sequential(
            nn.Linear(aux.shape[1] + 16 + 4 * 12 + 5 * conditional, 32),
            nn.SiLU(),
            nn.Dropout(0.14 if conditional else 0.16),
            nn.Linear(32, 1),
        )
        helper = nn.Linear(12, 1)
        modules = nn.ModuleList([encoder, pair, head, helper])
        opt = torch.optim.AdamW(
            modules.parameters(),
            lr=0.013 if conditional else 0.014,
            weight_decay=0.15 if conditional else 0.13,
        )

        def forward(fitting=False):
            hidden = encoder(x)
            current = hidden[ii]
            before = hidden[prior]
            now = current[:, None].expand_as(before)
            response = pair(torch.cat([now, before, now * before], 2))
            similarity = torch.sigmoid(helper(response).squeeze(-1))
            matches = (similarity * accepted).sum(1)
            scores = torch.sigmoid(response) * mask[:, :, None]
            chosen = scores * accepted[:, :, None] if conditional else scores
            counts = chosen.sum(1)
            divisor = (
                mass[:, None].clamp(min=1) if conditional else mask.sum(1, keepdim=True)
            )
            features = torch.cat(
                [
                    aux,
                    current,
                    scores[:, :3].sum(1) - 1.5,
                    (counts - 2.5).clamp(-2, 2),
                    chosen.max(1)[0],
                    counts * 3 / divisor - 1.5,
                ],
                1,
            )
            if conditional:
                features = torch.cat(
                    [
                        features,
                        torch.stack(
                            [
                                mass / 5,
                                (ranks - mass) / 3,
                                (goals - mass) / 3,
                                minimum - mass,
                                (matches - 2.5).clamp(-2, 2),
                            ],
                            1,
                        ),
                    ],
                    1,
                )
                if fitting:
                    features = features[train_rows]
            return head(features).flatten(), matches

        snapshots = []
        for step in range(1, max(checkpoints) + 1):
            modules.train()
            opt.zero_grad()
            p, matches = forward(fitting=True)
            target = y[ii][train_rows] if conditional else y[ii]
            loss = F.binary_cross_entropy_with_logits(p, target)
            if valid.any():
                penalty = F.binary_cross_entropy_with_logits(
                    (2.5 - matches[valid]) * 4, y[ii][valid]
                )
                loss = loss + (0.18 if conditional else 0.19) * penalty
            loss.backward()
            opt.step()
            if step in checkpoints:
                snapshots.append((layers(encoder), layers(pair), layers(head)))
                if conditional:
                    snapshots[-1] += (layers([helper])[0],)
        modules.eval()
        with torch.no_grad():
            final = torch.sigmoid(forward()[0]).numpy()
        return snapshots, final

    old = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            nets = []
            for seed in seeds:
                snapshots, pred = fit_one(seed)
                if not nets:
                    if conditional:
                        regions = (i, refs, active, x.numpy(), relation_position(t))
                        fn = conditional_head(t, regions, snapshots[-1])
                        check = fn(np.arange(len(i)), accepted.numpy())
                    else:
                        check = compare_scenes(t, snapshots[-1:])
                    np.testing.assert_allclose(check, pred, atol=1e-5, rtol=1e-5)
                nets.extend(snapshots)
        return nets
    finally:
        torch.set_num_threads(old)
