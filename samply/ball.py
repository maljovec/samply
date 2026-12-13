import numpy as np
import numpy.typing as npt


def uniform(count: int = 1, dimensionality: int = 2) -> npt.NDArray[np.float64]:
    samples = np.zeros((count, dimensionality))
    for i in range(count):
        X = np.random.normal(0, 1, dimensionality + 2)
        X /= np.linalg.norm(X)
        samples[i, :] = X[0:dimensionality]

    return samples
