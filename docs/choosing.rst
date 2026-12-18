Choosing a sampler
==================

Every point set samply makes is two choices (see :doc:`theory`): a **domain**,
where the points may lie, and a **strategy**, how they are placed. Pick the
domain for what a point means, then the strategy for what you need from the
points.

Choosing a domain
-----------------

* A point is a setting of several bounded inputs, such as the parameters of a
  simulation: :class:`~samply.Box`, the unit hypercube. A box of any size is
  ``Box(d).transform(matrix, offset)``; ``Box(d, periodic=True)`` wraps around,
  for angles and phases.
* A point lies within a distance of a center, such as a perturbation or a step:
  :class:`~samply.Ball`; an ellipsoid is ``Ball(d).transform(matrix)``.
* A point is a direction, such as a search direction or a viewpoint:
  :class:`~samply.Sphere`, the unit vectors.
* A point is a mixture, such as the proportions of the ingredients of an
  alloy or the shares of a budget: :class:`~samply.Simplex`.
* A point is a subspace, such as a plane to project data onto:
  :class:`~samply.Grassmannian`.
* A point must keep its component along a vector, such as a step along a level
  set: ``Ball(d).orthogonal_to(vector)`` or ``Sphere(d).orthogonal_to(vector)``.

Choosing a strategy
-------------------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - You need
     - Use
   * - Independent random points, as for Monte Carlo
     - :func:`~samply.uniform`
   * - An even cover for integration or an experiment, in any dimension, that
       more points can extend
     - :func:`~samply.sobol`, with a power of 2 points, or
       :func:`~samply.halton`, with any number
   * - Every input's range covered by a few runs over many inputs
     - :func:`~samply.lhs`, or :func:`~samply.latinized_cvt` to also keep the
       points apart, up to about 20 dimensions
   * - Points kept apart, but random-looking
     - :func:`~samply.poisson_disk`
   * - Points spread as evenly as possible
     - :func:`~samply.cvt`
   * - A sweep of a few inputs over a regular grid
     - :func:`~samply.grid`, in a box

:func:`~samply.cvt` pulls its points in from a boundary, so in a box or ball
it is only uniform in a few dimensions: from about five, its points are far
from uniform, and averages over them are biased (see :doc:`validation`). On
the sphere, a periodic box and the Grassmannian, which have no boundary, it
works in any dimension. :func:`~samply.poisson_disk` corrects for a boundary
and is uniform everywhere.

The figures below compare the strategies as the dimension grows, averaged over
a few seeds; :doc:`validation` measures them further, up to 50 dimensions.

Points in a box
---------------

Each strategy is measured against the same number of uniform random points, so
a value below 1 on the left and right, or above 1 in the middle, beats random.
Discrepancy measures how evenly the points fill the box, the closest pair
shows clumps, and the largest empty gap shows holes.

.. plot::
   :caption: 256 points from each strategy in a box, relative to 256 uniform
      random points (the dashed line at 1). A good strategy sits below the
      dashed line on the left and right and above it in the middle; the
      farther from the line, the bigger its edge over random points.

   import sampler_comparison
   sampler_comparison.box()

* :func:`~samply.sobol` is the most even by discrepancy in every dimension,
  with :func:`~samply.halton` close behind.
* :func:`~samply.lhs` evens out each input on its own, so it is more even than
  random points, but it clumps and leaves holes about as often as they do.
* :func:`~samply.poisson_disk` keeps points farthest apart and :func:`~samply.cvt`
  leaves the smallest holes, by a wide margin in two or three dimensions. From
  five dimensions a CVT is less even than random points by discrepancy, as it
  pulls its points in from the faces, where most of a high-dimensional box's
  volume lies.
* :func:`~samply.latinized_cvt` keeps most of a CVT's spacing while staying
  more even than random points up to about 20 dimensions.
* By 20 dimensions, a few hundred points from any strategy look much like
  random points: covering a high-dimensional space evenly takes far more
  points.

Points in a ball
----------------

.. plot::
   :caption: 256 points from each strategy in a ball, relative to 256 uniform
      random points (the dashed line at 1). A good strategy sits above the
      dashed line on the left and below it on the right.

   import sampler_comparison
   sampler_comparison.ball()

* :func:`~samply.poisson_disk` keeps points farthest apart and :func:`~samply.cvt`
  leaves the smallest holes, in every dimension. These measure spacing, not
  where the points are: in a ball from about five dimensions, a CVT pulls
  away from the surface (see :doc:`validation`), while Poisson disk stays
  uniform.
* :func:`~samply.sobol` and :func:`~samply.halton` carry low-discrepancy
  sequences into the ball by a map that keeps volume. They are better spaced
  than random points in every dimension, and unbiased.

Directions
----------

.. plot::
   :caption: 128 directions from each strategy, as angles, with 128 random
      directions dashed for reference. A good strategy sits above the dashed
      line on the left and below it on the right.

   import sampler_comparison
   sampler_comparison.sphere()

:func:`~samply.cvt` and :func:`~samply.poisson_disk` keep directions farthest
apart and leave the smallest gaps, in every dimension; the sphere has no
boundary, so they are unbiased here. :func:`~samply.sobol` and
:func:`~samply.halton` do a little better than random directions, and
:func:`~samply.lhs` about as well as them. As in a box, the advantage shrinks
as the dimension grows, and in high dimensions any two random directions are
already nearly orthogonal.

Subspaces
---------

On the Grassmannian, :func:`~samply.uniform`, :func:`~samply.poisson_disk` and
:func:`~samply.cvt` all work, compared by the angles between subspaces. A CVT
comes within about a degree of the best packings known: 12 lines of the plane
15 degrees apart, and 6 lines or planes of 3-D space 63 degrees apart. For
lines and hyperplanes, :func:`~samply.sobol`, :func:`~samply.halton` and
:func:`~samply.lhs` work too, through a map from the hypercube, and Sobol'
integrates best in a few dimensions. For subspaces of other ranks no map from
the hypercube is known that keeps uniform subspaces uniform, so those
strategies do not apply.

Cost
----

How long a strategy takes depends on the machine, so these are rough tiers
rather than timings.

* **Instant**: :func:`~samply.uniform`, :func:`~samply.grid`,
  :func:`~samply.lhs`, :func:`~samply.halton` and :func:`~samply.sobol` take
  milliseconds for thousands of points in any dimension, and memory only for
  the points themselves.
* **Seconds**: :func:`~samply.cvt` and :func:`~samply.latinized_cvt` refine
  their points over many rounds of random queries, taking under a second for
  a thousand points in two dimensions and a few seconds in ten. They take
  longer with more points, more dimensions or a smaller ``epsilon``, but
  little memory.
* **Seconds, growing quickly in high dimensions**: :func:`~samply.poisson_disk`
  starts from several times as many random points as it returns and removes
  the most crowded ones. In two or three dimensions only nearby points matter,
  so ten thousand points take under a second, as do four thousand in a box or
  ball in ten. On a sphere or periodic box in higher dimensions nearly every
  pair of points is nearby, so the time grows with the square of the number
  of points: four thousand points in ten dimensions take about five seconds
  on a sphere and fifteen in a periodic box. Its memory stays modest either
  way.
