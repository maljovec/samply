================================================================================
How we know it works
================================================================================

A picture shows a sampler at work in two or three dimensions. Above that, no
picture can show it doing the wrong thing, so samply relies on two other kinds
of evidence: what the mathematics guarantees, and what can be measured. This
page sets out both, for every strategy on every domain, up to 50 dimensions.

Two questions are easy to run together, and get different answers:

1. **Is each point distributed correctly?** A uniform sampler's points must
   be no likelier in one part of the domain than another, in any dimension.
2. **Are the points spread more evenly than random ones?** That is what the
   strategies other than :func:`samply.uniform` are for, and what they trade
   cost for.

Is each point distributed correctly?
====================================

What is guaranteed
------------------

- :func:`samply.uniform` draws each point exactly from the domain's uniform
  distribution.
- :func:`samply.lhs`, :func:`samply.halton` and :func:`samply.sobol` place
  each point uniformly in the unit hypercube: that is what the random
  positions within an interval, the digit permutations and the scrambling
  do. Each domain's ``from_cube`` sends equal volumes of the hypercube to
  equal volumes of the domain, by the inverse of each coordinate's
  distribution, so every point it receives is exactly uniform there too, in
  any dimension. The map changes the shapes of the hypercube's cells (most
  near a sphere's poles and the center of a ball), which changes how points
  relate to each other, but not where each one falls.
- On a domain with no boundary, the sphere, a periodic box or the
  Grassmannian, :func:`samply.poisson_disk` and :func:`samply.cvt` treat
  every place alike, so by symmetry each point is exactly uniform.
- Near a boundary, Poisson disk sample elimination would keep too many
  points, since part of their neighborhood lies outside the domain where no
  points can crowd them. It divides each point's crowding by the part of its
  neighborhood inside, which restores uniformity, as the measurements below
  confirm. A CVT pulls its points in from a boundary by design, so it is not
  uniform near one.

What is tested
--------------

``samply/tests/test_validation.py`` checks each of these claims on every
domain at 2, 5, 10, 20 and 50 dimensions, with 16,384 points (1,024 for the
slower Poisson disk, and 256 for CVT). It compares, against their exact laws for
uniform points:

- the projection ``v . x`` of the points onto every coordinate axis and a few
  random directions; in a ball or on a sphere, ``(1 + v . x) / 2`` is Beta
  distributed. The coordinate axes are where a map from the hypercube would
  show its seams.
- the fraction ``r ** d`` of a ball within radius ``r``;
- each coordinate of a box, which is uniform;
- the mean and covariance, to within six standard errors.

To show the checks are strong enough to matter, the same file plants the
mistakes they exist to catch and requires every one to be caught: a wrong
parameter in the map from the hypercube, a map that covers half the circle,
one axis of a 50-dimensional ball or sphere stretched by 5%, and one
coordinate of a 50-dimensional box bent.

Are the points spread more evenly?
==================================

Here the guarantees are weaker. The classic bound on a low-discrepancy
sequence's integration error (Koksma-Hlawka) does not survive a map whose
derivative blows up, as ``from_cube``'s does at a sphere's poles. What does
survive is Owen's result for scrambled nets: their estimate of an integral is
unbiased, and its variance shrinks faster than random points' for any
square-integrable function, which a mapped function still is. How much faster,
in a given dimension and at a given number of points, can only be measured.

The measurements below average 50 seeds of 256 points each, at 2 to 50
dimensions. ``docs/validation/measure.py`` makes them; they were last made at
samply |validation_version|, on |validation_date|.

On the Grassmannian, the dimension is that of the space the subspaces lie in,
and the subspaces have rank 1, 2, 3, 5 and 10 in 2, 5, 10, 20 and 50
dimensions. Only :func:`samply.uniform`, :func:`samply.poisson_disk` and
:func:`samply.cvt` apply there, since it has no map from the hypercube, and
the last two stop at 20 dimensions: a subspace of 50-dimensional space is
spaced apart from the others through its projection matrix, with 2,500
coordinates, and 256 subspaces of rank 10 take about two minutes for CVT and
fifteen for Poisson disk, for each of the 50 seeds.

Integration error
-----------------

The integral of a function over the domain, estimated by its mean over the
points: for the smooth function ``exp(2 v . x)``, and for the indicator of a
region holding a quarter of the domain (a cap ``v . x > t`` of a ball or
sphere, a corner of a box), with ``v`` a random unit vector for each seed. On
the Grassmannian, the same function and region are of ``q = |B^T v|^2``, the
squared length of ``v`` projected onto the subspace with orthonormal basis
``B``, which is Beta distributed for uniform subspaces: the mean of ``exp(2
q)`` and the region where ``q`` is above its upper quartile. Both integrals
are known exactly. Each line is a strategy's root mean square error
divided by random points': below the dashed line at 1, it beats random. A
point marked "below" is smaller than a thousandth: on the circle, 256 Halton
points are exactly evenly spaced, which integrates a smooth function to
rounding error.

.. plot::
   :caption: Error integrating a smooth function, relative to uniform random
      points, by dimension.

   from validation_plots import integration
   integration("smooth")

.. plot::
   :caption: Error measuring a region holding a quarter of the domain,
      relative to uniform random points, by dimension.

   from validation_plots import integration
   integration("region")

The same smooth-function errors relative to uniform, by dimension:

.. rubric:: Box

.. validation-table:: smooth Box

.. rubric:: Box (periodic)

.. validation-table:: smooth Torus

.. rubric:: Ball

.. validation-table:: smooth Ball

.. rubric:: Sphere

.. validation-table:: smooth Sphere

.. rubric:: Grassmannian

.. validation-table:: smooth Grassmannian

How the error shrinks with more points, in 10 dimensions, against the rates
``n^(-1/2)``, random points', and ``n^(-1)``:

.. plot::
   :caption: Error integrating a smooth function in 10 dimensions, by the
      number of points.

   from validation_plots import convergence
   convergence("smooth")

Distance from uniform
---------------------

The largest Kolmogorov-Smirnov distance between the points' projections (a
ball's radii, and ``q`` on the Grassmannian) and their exact laws for uniform
points. Random points sit at a
floor set by their number alone; a strategy above it is not uniform point by
point.

.. plot::
   :caption: How far each strategy's points are from uniform, by dimension.
      Uniform random points mark the floor.

   from validation_plots import drift
   drift()

Spacing
-------

The mean distance from a point to its nearest neighbor, relative to random
points'. Subspaces are compared by the chordal distance.

.. plot::
   :caption: Mean nearest-neighbor distance relative to uniform random points,
      by dimension.

   from validation_plots import spacing
   spacing()

Discrepancy
-----------

The centered L2 discrepancy, a standard measure of how evenly points cover a
box, relative to random points'. In high dimensions it rewards points bunched
near the center of the box, so it flatters a CVT of a 50-dimensional box,
whose points collapse there; the distance from uniform above shows what
happened.

.. plot::
   :caption: Centered L2 discrepancy in a box, relative to uniform random
      points, by dimension.

   from validation_plots import discrepancy
   discrepancy()

What the measurements show
==========================

**Every point of** :func:`samply.uniform`, :func:`samply.lhs`,
:func:`samply.halton` **and** :func:`samply.sobol` **is uniform, in every
domain and dimension measured.** Their distance from uniform sits at or below
random points' floor up to 50 dimensions, as the guarantees say it must.

**Sobol' integrates best, in every domain, through 50 dimensions.** Its error
on the smooth function is 1-14% of random points' in a box and 3-23% in a
ball or on a sphere, and in 10 dimensions it shrinks about like ``n^(-1)`` in
a box and ``n^(-0.8)`` in a ball or on a sphere, against random points'
``n^(-0.5)``: the map from the hypercube keeps most of the advantage. Halton
comes close, though its advantage fades faster with dimension. LHS helps less,
since it only evens out one coordinate at a time. On the indicator of a
region, where the function jumps, every gain is smaller: from 10 dimensions,
about half to two thirds of random points' error.

**CVT is biased in a box or ball, increasingly with dimension.** A CVT pulls
its points away from a boundary. In two dimensions the effect is slight. From
about five dimensions, where most of the volume lies near the boundary, its
points are far from uniform: a CVT of a 50-dimensional ball puts nearly every
point deeper inside than uniform points would be, and in a box from 10
dimensions it measures the quarter-volume region about 25 times worse than
random points. Its errors stop shrinking as points are added, the mark of a
bias rather than noise, and from about 10 dimensions its points crowd the
middle so much that they lie closer together than random points.

**Poisson disk is unbiased everywhere.** Its correction for the part of a
neighborhood outside a box or ball keeps its points as uniform as random
points' in every dimension measured, and its errors shrink as points are
added. Before the correction, its points crowded the boundary: its distance
from uniform in a ball was 0.31 to 0.49 from five dimensions up, against 0.08
to 0.10 for random points, and it measured the quarter-volume region of a box
four to five times worse than random points from 10 dimensions up.

**Without a boundary, Poisson disk and CVT are both unbiased.** On the sphere
and in the periodic box, their points are as uniform as random points' in
every dimension, they spread points apart, and their errors shrink as points
are added, though their advantage over random points fades with dimension.

**On the Grassmannian, Poisson disk and CVT are unbiased too, and Poisson
disk integrates best.** Through 20 dimensions, the distance from uniform of
both is 0.3 to 0.9 of random points': their subspaces are, if anything, more
evenly spread than random. Poisson disk's error on the smooth function is
24-44% of random points', and on the region above the upper quartile 29-78%;
in 10 dimensions its error shrinks about like ``n^(-0.9)``, to 11% of random
points' at 1,024 subspaces. CVT's error on the smooth function is 27-61% of
random points' from five dimensions, but it shrinks less steadily, barely
changing from 64 to 256 subspaces in 10 dimensions. On the lines of the plane,
as on the circle, CVT keeps its points apart but integrates no better than
random points: its points' density still varies around the circle. Both
spread subspaces apart, with nearest neighbors 80% farther than random
points' in two dimensions, 27% in five and a few percent from 10.

**Every advantage fades with dimension.** At a fixed 256 points, nearest
neighbor distances, discrepancy and integration errors all move toward random
points' as the dimension grows: in 50 dimensions, 256 points are too few for
any design to cover the space, and distances between random points bunch up
around the same value, leaving little to improve.

**What this means for choosing a strategy.** For a uniform design of a box,
ball or sphere in more than a few dimensions, use :func:`samply.sobol` (with a
power of 2 points) or :func:`samply.halton`. :func:`samply.poisson_disk`
keeps points apart without bias in any domain, though its edge over random
points fades with dimension. Keep :func:`samply.cvt` for a box or ball in a
few dimensions, or for the sphere and the periodic box in any number. For
subspaces, :func:`samply.poisson_disk` integrates best of the strategies that
apply, in the dimensions measured.

**Cost.** :func:`samply.poisson_disk` slows with many points in higher
dimensions on a domain without a boundary, where most candidates are each
other's neighbors: 4,096 points in 10 dimensions take about five seconds on a
sphere and fifteen in a periodic box, and under two in a box or ball.
