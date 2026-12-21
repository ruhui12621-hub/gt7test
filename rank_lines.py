import itertools

import numpy as np

from local_sim import fit_car, simulate

policies = np.array(
    list(
        itertools.product(
            range(-12, 13, 2),
            range(-12, 13, 2),
            [198, 210, 218, 225],
            [163, 180, 198, 210, 225],
        )
    )
)


def search(traces, anchors):
    trace = traces[-1]
    car = fit_car(traces)
    scores = []
    for args in [
        (),
        (0.66, 10, 0.13, 0.26, 10.3),
        (0.8, 12, 0.15, 0.38, 11),
        (0.72, 11, 0.14, 0.30, 10.1),
    ]:
        r, _p = simulate(trace, anchors, policies, car, *args)
        scores.append(r)

    a = np.array(scores)
    good = a[:, :, 4].all(0)
    if not good.any():
        raise ValueError("No feasible candidates")
    order = np.flatnonzero(good)[np.argsort(a[:, good, 0].mean(0))]
    return policies[order], a[:, order]
