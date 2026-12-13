"""Check the exact subject-count recurrence against a small exhaustive example."""

from itertools import product

import numpy as np
import pandas as pd

from hunt_out.subjects16 import (
    fit_subjects,
    subject_choices,
    subject_distribution,
    subject_inputs,
    subject_marginals,
)


def story(words, quota):
    return pd.DataFrame(
        {
            "title": words,
            "text": words,
            "size7": len(words),
            "rank7": np.arange(len(words)),
            "goal7": quota,
        }
    )


def exhaustive(p, quota):
    result = np.zeros(len(p))
    for labels in product(range(4), repeat=len(p)):
        mass = np.prod(p[np.arange(len(p)), labels])
        counts = [0] * 4
        for i, label in enumerate(labels):
            if sum(counts) >= quota:
                break
            if label == 3 or counts[label] < 3:
                counts[label] += 1
                result[i] += mass
    return result


def test_exact_marginals_with_mixed_subjects():
    rng = np.random.default_rng(930)
    p = rng.dirichlet([1.0, 0.5, 0.5, 0.5], 7)
    for quota in (4, 6):
        t = story(["scene"] * len(p), quota)
        out = subject_marginals(t, p)
        np.testing.assert_allclose(out, exhaustive(p, quota), atol=1e-10)
        assert out.sum() <= quota + 1e-10


def test_exhausted_subject_does_not_consume_a_slot_or_affect_other_stories():
    a = story(["portrait"] * 4 + ["sky", "new", "new"], 5)
    b = story(["new"] * 8, 4)
    c = story(["sky"] * 3, 4)
    t = pd.concat([a, c, b])
    kinds = t.title.map({"portrait": 1, "sky": 2, "new": 3}).to_numpy()
    p = np.eye(4)[kinds]
    out = subject_marginals(t, p)
    later = t.rank7.to_numpy() >= 3
    np.testing.assert_array_equal(out[later], [0, 1, 1, 0, 1, 0, 0, 0, 0])
    np.testing.assert_array_equal(out[: len(a)], subject_marginals(a, p[: len(a)]))


def test_subject_inputs_ignore_training_targets_and_preserve_prior():
    t = story(["portrait"] * 4 + ["mountain", "lake"], 5)
    x, priors = subject_inputs(t)
    params = ((np.zeros((x.shape[1], 1)), np.zeros(1)), (np.zeros((1, 4)), np.zeros(4)))
    p = subject_distribution(x, priors[0], params)
    assert p[0, 1] > p[-1, 1] and p[-1, 2] > p[0, 2]
    np.testing.assert_allclose(p.sum(1), 1)
    expected = subject_choices(t, [(0, params)])
    np.testing.assert_allclose(expected, exhaustive(p, 5)[3:])
    assert expected[0] < expected[1]
    for key in (True, False):
        got = subject_choices(t.assign(key=key, story_type="anything"), [(0, params)])
        np.testing.assert_array_equal(got, expected)


def test_training_without_a_fourth_candidate_skips_the_subject_model():
    assert fit_subjects(story(["sky"] * 3, 4)) == []
