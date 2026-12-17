================================================================================
API Documentation
================================================================================

samply 1.0 (in progress)
========================

The API described in :doc:`theory`: one function per strategy, and one small
object per domain. It is being built alongside the modules below, which it
will replace.

Strategies
~~~~~~~~~~

.. autofunction:: samply.uniform

.. autofunction:: samply.poisson_disk

.. autofunction:: samply.cvt

.. autofunction:: samply.latinized_cvt

.. autofunction:: samply.lhs

.. autofunction:: samply.halton

.. autofunction:: samply.sobol

.. autofunction:: samply.grid

Domains
~~~~~~~

.. autoclass:: samply.Box
    :members:

.. autoclass:: samply.Ball
    :members:

.. autoclass:: samply.Sphere
    :members:

.. autoclass:: samply.Grassmannian
    :members:

.. autoclass:: samply.Transformed
    :members:

.. autoclass:: samply.Domain
    :members:

Space-filling designs
=====================

Ball
~~~~

.. automodule:: samply.ball
    :members:
    :undoc-members:

Directional
~~~~~~~~~~~

.. automodule:: samply.directional
    :members:
    :undoc-members:

Hypercube
~~~~~~~~~

.. automodule:: samply.hypercube
    :members:
    :undoc-members:
    :exclude-members: normal, multimodal

Subspace
~~~~~~~~

.. automodule:: samply.subspace
    :members:
    :undoc-members:

Nullspace
~~~~~~~~~

.. autofunction:: samply.nullspace

Synthetic test data
===================

Fixed shapes and clusters built as test sets for topology and clustering
experiments. They are not designs for covering a space.

Datasets
~~~~~~~~

.. automodule:: samply.datasets
    :members:

Shape
~~~~~

.. automodule:: samply.shape
    :members:
    :undoc-members:

Hypercube
~~~~~~~~~

.. autofunction:: samply.hypercube.normal

.. autofunction:: samply.hypercube.multimodal
