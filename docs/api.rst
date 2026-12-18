================================================================================
API Documentation
================================================================================

samply has one function per strategy and one small object per domain, as
:doc:`theory` describes: call a strategy with a number of points and a domain,
such as ``samply.sobol(256, samply.Box(5))``.

Strategies
==========

.. autofunction:: samply.uniform

.. autofunction:: samply.poisson_disk

.. autofunction:: samply.cvt

.. autofunction:: samply.latinized_cvt

.. autofunction:: samply.lhs

.. autofunction:: samply.halton

.. autofunction:: samply.sobol

.. autofunction:: samply.grid

Domains
=======

.. autoclass:: samply.Box
    :members:

.. autoclass:: samply.Ball
    :members:

.. autoclass:: samply.Sphere
    :members:

.. autoclass:: samply.Simplex
    :members:

.. autoclass:: samply.Grassmannian
    :members:

.. autoclass:: samply.Stiefel
    :members:

.. autoclass:: samply.Transformed
    :members:

.. autoclass:: samply.Domain
    :members:

Synthetic test data
===================

Fixed shapes and clusters built as test sets for topology and clustering
experiments. They are not designs for covering a space.

.. automodule:: samply.datasets
    :members:
