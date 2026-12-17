Choosing a sampler
==================

samply's samplers fall into two groups. The space-filling designs in
:mod:`samply.hypercube`, :mod:`samply.ball`, :mod:`samply.directional` and
:mod:`samply.subspace` place points to cover a space, for experiments,
integration or search. The synthetic test data in :mod:`samply.shape`, plus
:func:`hypercube.normal() <samply.hypercube.normal>` and
:func:`hypercube.multimodal() <samply.hypercube.multimodal>`, are fixed shapes
and clusters built as test sets for topology and clustering experiments; they
are not designs for covering a space.

The figures below compare the designs as the dimension grows, averaged over a
few seeds. For the ideas behind the samplers, and how they fit together, see
:doc:`theory`.

Points in the hypercube
-----------------------

Each design is measured against the same number of uniform random points, so
a value below 1 on the left and right, or above 1 in the middle, beats random.
Discrepancy measures how evenly the points fill the cube, the closest pair
shows clumps, and the largest empty gap shows holes.

.. plot::
   :caption: 256 points from each hypercube design, relative to 256 uniform
      random points (the dashed line at 1). A good design sits below the
      dashed line on the left and right and above it in the middle; the
      farther from the line, the bigger its edge over random points.

   import sampler_comparison
   sampler_comparison.hypercube()

* :func:`hypercube.halton() <samply.hypercube.halton>` is the most even by discrepancy in every
  dimension, and it can be extended by asking for more points.
* :func:`hypercube.lhs() <samply.hypercube.lhs>` guarantees evenly spread one-dimensional
  projections, but not much more: it clumps and leaves holes about as often as
  random points do.
* :func:`hypercube.cvt() <samply.hypercube.cvt>` keeps points farthest apart and leaves the
  smallest holes, by a wide margin in low dimensions. In five dimensions and up
  it is less even than random points by discrepancy, because each point moves
  to the center of its region, which pulls points in from the faces and
  corners where most of the volume of a high-dimensional cube lies.
* :func:`hypercube.poisson_disk() <samply.hypercube.poisson_disk>` keeps points as far apart as
  :func:`hypercube.cvt() <samply.hypercube.cvt>` does, but stays more even than random points
  in every dimension, since it reaches the faces and corners. Its points are
  random rather than settled into a regular pattern.
* By 20 dimensions, a few hundred points from any design look much like random
  points: covering a high-dimensional space evenly takes far more points.

:func:`hypercube.grid() <samply.hypercube.grid>` is left out, since it only makes a complete grid
when the number of points is a perfect power of the dimension.

Points in the ball
------------------

Each design is measured against the same number of uniform random points, as
in the hypercube.

.. plot::
   :caption: 256 points from each ball design, relative to 256 uniform random
      points (the dashed line at 1). A good design sits above the dashed line
      on the left and below it on the right.

   import sampler_comparison
   sampler_comparison.ball()

* :func:`ball.poisson_disk() <samply.ball.poisson_disk>` keeps points farthest
  apart in every dimension, though by ten dimensions it leaves holes as large
  as random points do.
* :func:`ball.cvt() <samply.ball.cvt>` leaves the smallest holes in every
  dimension. Like :func:`hypercube.cvt() <samply.hypercube.cvt>`, it pulls its
  points in from the surface, where most of a high-dimensional ball's volume
  lies, and by 20 dimensions its closest pair is closer than random.
* :func:`ball.sobol() <samply.ball.sobol>` maps a low-discrepancy sequence into
  the ball. Its points are closer together than the other two's in low
  dimensions, but better spaced than random points in every dimension, and it
  costs little more than random points and can be extended by asking for
  more points.

Directions
----------

.. plot::
   :caption: 100 directions from each directional sampler, as angles, with
      100 random directions dashed for reference. A good sampler sits above
      the dashed line on the left and below it on the right.

   import sampler_comparison
   sampler_comparison.directional()

:func:`directional.cvt() <samply.directional.cvt>` keeps directions farther apart and leaves
smaller gaps than :func:`directional.uniform() <samply.directional.uniform>` in every dimension. As
with points in the hypercube, the advantage shrinks as the dimension grows, and
in high dimensions any two random directions are already nearly orthogonal.

Cost
----

How long a sampler takes depends on the machine, so these are rough tiers
rather than timings.

* **Instant**: the random samplers (:func:`hypercube.uniform() <samply.hypercube.uniform>`,
  :func:`ball.uniform() <samply.ball.uniform>`, :func:`directional.uniform() <samply.directional.uniform>`),
  :func:`hypercube.grid() <samply.hypercube.grid>`, :func:`hypercube.lhs() <samply.hypercube.lhs>`,
  :func:`hypercube.halton() <samply.hypercube.halton>` and
  :func:`ball.sobol() <samply.ball.sobol>` take milliseconds for thousands of points in
  any dimension, and memory only for the points themselves.
* **Seconds**: :func:`hypercube.cvt() <samply.hypercube.cvt>`,
  :func:`ball.cvt() <samply.ball.cvt>` and
  :func:`directional.cvt() <samply.directional.cvt>` refine their points over many rounds of
  random queries, taking under a second for a thousand points in two
  dimensions and several seconds in ten. They take longer with more points,
  more dimensions or a smaller ``epsilon``, but little memory.
* **Seconds, growing quickly in high dimensions**:
  :func:`hypercube.poisson_disk() <samply.hypercube.poisson_disk>`, like
  :func:`ball.poisson_disk() <samply.ball.poisson_disk>`, starts from several times as many
  random points as it returns and removes the most crowded ones. In two or
  three dimensions only nearby points matter, so ten thousand points take a
  couple of seconds. In higher dimensions nearly every pair of points is
  nearby, so the time grows with the square of the number of points: a
  thousand points in ten dimensions take a few seconds, and five times as
  many take more than a minute. Its memory stays modest either way.
