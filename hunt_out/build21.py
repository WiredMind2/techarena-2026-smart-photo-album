"""Start uncommon celebration cues from related weights, then fit whole stories."""

import argparse

import build7
import build18
import build20
import cv7
import train7
from threadpoolctl import threadpool_limits

from hunt_out.moments20 import occasion_priors

ZIP = build7.ROOT / "submissions" / "submission_occasions.zip"
source = build20.source


def fit(albums):
    return build18.fit(albums, initialize=occasion_priors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cv", choices=["sorted", "rotated"])
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.cv:
            cv7.run(args.cv == "rotated", source=source, fit_choice=fit, version="21")
        else:
            build7.build(
                fit(train7.albums()), output=ZIP, script=source(), label="occasions"
            )
