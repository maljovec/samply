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

A Python library for generating space-filling sample sets of low to moderate
dimensional data from domains including:

* Euclidean space
* Grassmannian atlas
* Surface of an n-Sphere

.. LONG_DESCRIPTION

A Collection of Space-filling Sampling Designs for Arbitrary Dimensions.
The API is structured such that the top level packages represent the shape
of the domain you are interested in. All of them are space-filling designs
except shape, and normal and multimodal in hypercube, which are synthetic
test data sets built for topology and clustering experiments:

* ball - The n-dimensional solid unit ball
* directional - The space of unit length directions in n-dimensional space. You can also consider this a sampling of the boundary of the n-dimensional unit ball.
* hypercube - The n-dimensional solid unit hypercube :math:`x \\in [0,1]^n`.
* subspace - Sampling the (n-1)-dimensional subspace orthogonal to a vector or sampling the Grassmannian Atlas of projections from a dimension n to a lower dimension m.
* shape - a collection of test shapes in the n-dimensional unit hypercube: solid spherical shells, and thin, noisy bands around a cross, a curve and parallel stripes. The cross is non-manifold where its branches meet. For now these must all be sampled using a uniform distribution.

Within each module is a list of ways to fill the space of the samples.
Note, that not all of the methods listed below are applicable to the modules
listed above. They include:

* Uniform - a random, uniform distribution of points (available for ball, directional, hypercube, subspace (orthogonal_ball and orthogonal_directional), and shape)
* Grid - a regular grid of points (available for hypercube)
* Normal - a fixed Gaussian test set centered in the hypercube (available for hypercube)
* Multimodal - a mixture of Gaussian clusters as a test set (available for hypercube)
* CVT - an approximate centroidal Voronoi tessellation of the points constrained to the given space (available for hypercube, ball and directional, and for subspace's orthogonal_ball and orthogonal_directional through their sampler argument)
* Latinized CVT - a CVT adjusted so every one-dimensional projection is evenly spread, as in LHS (available for hypercube)
* LHS - a Latin hypercube sampling design of points constrained to the space (available for hypercube)
* Halton - a deterministic, low-discrepancy sequence of points (available for hypercube)
* Sobol - a scrambled Sobol' low-discrepancy sequence of points (available for hypercube and ball, and for subspace's orthogonal_ball through its sampler argument)
* Poisson disk - random points no two of which are close together, by weighted sample elimination (available for hypercube, ball and directional, and for subspace's orthogonal_ball and orthogonal_directional through their sampler argument)

The python CVT code is adapted from a C++ implementation provided by
Carlos Correa. The Grassmannian sampler is adapted from code from Shusen
Liu.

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

You can use the library from python such as the examples below::

    import samply

    direction_samples = samply.directional.uniform(10000, 2)
    ball_samples = samply.ball.uniform(10000, 2)
    scvt_samples = samply.directional.cvt(10000, 2)
    cvt_samples = samply.hypercube.cvt(10000, 2)

    projection_samples = samply.subspace.grassmannian(10000, 3, 2)

The ``*samples`` variables will be NxD matrices where N is the number of samples requested and D is the dimensionality of the sampler or the requested dimensionality.

.. end-usage


.. testing

Testing
=======

The test suite can be run with pytest from the repository root::

    pytest

.. end-testing

.. example

Example
=======

To test drive a subset of the different samplers in action, check out this little `web app <https://samply.appspot.com/>`_ hosted on the Google Cloud Platform which is using samply under the covers. Note, the CVT is still rather inefficient for larger sample sizes.

.. end-example

.. todo

What's Next
===========

Forthcoming:
 * Improved documentation

.. end-todo
