=======
samply
=======

.. badges

.. image:: https://img.shields.io/pypi/v/samply.svg
        :target: https://pypi.python.org/pypi/samply
        :alt: Latest Version on PyPI
.. image:: https://img.shields.io/pypi/dm/samply.svg?label=PyPI%20downloads
        :target: https://pypi.org/project/samply/
        :alt: PyPI downloads

.. image:: https://github.com/maljovec/samply/actions/workflows/quality.yaml/badge.svg?branch=main
        :target: https://github.com/maljovec/samply/actions
        :alt: Code Quality Test Results
.. image:: https://github.com/maljovec/samply/actions/workflows/test.yaml/badge.svg?branch=main
        :target: https://github.com/maljovec/samply/actions
        :alt: Test Suite Results

.. image:: https://coveralls.io/repos/github/maljovec/samply/badge.svg?branch=main
        :target: https://coveralls.io/github/maljovec/samply?branch=main
        :alt: Coveralls
.. image:: https://readthedocs.org/projects/samply/badge/?version=latest
        :target: https://samply.readthedocs.io/en/latest/?badge=latest
        :alt: ReadTheDocs

.. image:: https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json
        :target: https://github.com/astral-sh/ruff
        :alt: Ruff
.. image:: https://img.shields.io/badge/License-BSD_3--Clause-blue.svg
        :target: https://opensource.org/licenses/BSD-3-Clause
        :alt: BSD 3-Clause License

.. end_badges

.. logo

.. .. image:: docs/_static/samply.svg
..    :align: center
..    :alt: samply

.. end_logo

.. introduction

samply places points in a space evenly, in any number of dimensions: designs
for computer experiments, quasi-Monte Carlo integration, search directions,
random projections and more.

.. LONG_DESCRIPTION

Every point set is two choices: a **domain**, where the points may lie, and a
**strategy**, how they are placed. Any strategy works on any domain that can
answer what it needs.

Domains:

* ``Box`` - the unit hypercube, optionally periodic; ``transform`` gives a box
  of any size
* ``Ball`` - the solid unit ball; ``transform`` gives an ellipsoid
* ``Sphere`` - the unit vectors, or directions
* ``Simplex`` - mixtures, whose shares are nonnegative and sum to 1
* ``Grassmannian`` - the k-dimensional subspaces through the origin
* ``Stiefel`` - ordered frames of k orthonormal vectors, such as orientations
* ``orthogonal_to(vector)`` - the ball or directions of the hyperplane a vector
  is normal to

Strategies:

* ``uniform`` - independent random points
* ``sobol`` and ``halton`` - low-discrepancy sequences, the most even cover
  for integration in any dimension
* ``lhs`` - a Latin hypercube, which evens out every input on its own
* ``poisson_disk`` - random points, no two close together, by weighted sample
  elimination
* ``cvt`` - a centroidal Voronoi tessellation, the most evenly spread points
* ``latinized_cvt`` - a CVT whose inputs are each evenly spread, in a box
* ``grid`` - a regular grid, in a box

The ``datasets`` module holds synthetic test data with known structure, such as
shells, clusters and curves, for topology and clustering experiments.

The documentation explains how to choose a domain and a strategy, and checks
every strategy against exact laws in up to 50 dimensions:
https://samply.readthedocs.io

The CVT code is adapted from a C++ implementation by Carlos Correa, and the
Grassmannian sampler from code by Shusen Liu.

.. END_LONG_DESCRIPTION

.. end_introduction

.. install

Installation
============

samply is available on PyPI::

    pip install samply

Otherwise, you can download the repository for the most cutting edge additions::

    git clone https://github.com/maljovec/samply.git
    cd samply
    pip install .

.. end-install

.. usage

Usage
=====

Call a strategy with a number of points and a domain::

    import samply

    points = samply.sobol(256, samply.Box(5), rng=0)
    disk = samply.cvt(100, samply.Ball(2), rng=0)
    directions = samply.poisson_disk(40, samply.Sphere(3), rng=0)
    planes = samply.uniform(10, samply.Grassmannian(5, 2), rng=0)
    level_set = samply.cvt(20, samply.Sphere(3).orthogonal_to([1, 1, 1]), rng=0)

Each returns a ``(count, dimension)`` array of points, or ``(count, dimension,
k)`` orthonormal bases on the Grassmannian. ``rng`` is a seed or a
``numpy.random.Generator``; the same seed gives the same points.

.. end-usage


.. testing

Testing
=======

The test suite can be run with pytest from the repository root::

    pytest

.. end-testing
