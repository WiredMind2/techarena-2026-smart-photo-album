"""Run both full-pipeline five-fold checks with --rotated selecting the second split."""

import argparse

import build8
import cv7
import train8
from threadpoolctl import threadpool_limits

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rotated", action="store_true")
    with threadpool_limits(limits=1):
        cv7.run(
            ap.parse_args().rotated,
            source=build8.source,
            fit_choice=train8.fit,
            version="8",
        )
