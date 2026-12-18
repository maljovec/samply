Theory
======

This page explains the ideas samply is organized around, and the design of
samply 1.0 that follows from them. For practical advice on which sampler to
use, see :doc:`choosing`.

What samply is for
------------------

samply generates sets of points in arbitrary dimension for exploring, testing,
and visualizing functions and algorithms.
Typical uses are:

* designs of computer experiments: where to run a simulation, or evaluate a
  model, when each run is expensive;
* sets of directions to search or look along, or subspaces to project data
  onto;
* discretizing a continuous domain into points that structure, such as a
  graph or a triangulation, can then be built on.

Three independent choices
-------------------------

Every set of points samply makes comes from three choices, which can be made
independently of each other.

**Domain**
   Where the points may lie: within a hypercube, a unit ball or a simplex, the
   directions in some number of dimensions (the surface of that unit ball),
   the subspaces of a higher-dimensional space, or, in limited capacity,
   constrained to a predefined shape within one of these domains.

**Density**
   How likely each place in the domain is. Most samplers are uniform, so every
   region of the same size gets the same share of points on average. A
   Gaussian density instead crowds points toward its center.

**Strategy**
   How the points are placed, given the domain and density:

   * *independent random*: each point is drawn on its own. Simple and
     unbiased, but random points clump together in some places and leave
     holes in others.
   * *stratified*: the domain is cut into equal pieces, and each piece gets
     its share of points. A Latin hypercube cuts every coordinate into
     ``count`` intervals and puts one point in each.
   * *low-discrepancy*: a deterministic sequence, such as Halton's or
     Sobol', whose points fill every box-shaped region in proportion to its
     volume, as closely as possible. These are best for estimating averages
     and integrals.
   * *space-filling*: points are pushed apart, so no two are close and no
     region is left empty. A centroidal Voronoi tessellation (CVT) and
     Poisson disk sampling are the two space-filling strategies in samply.

The domains
-----------

Each domain comes with its own way of measuring how far apart two points are.
That distance is what space-filling strategies spread points by, and what
"evenly spread" means.

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - Domain
     - What a point is
     - Distance
   * - Box
     - A point in the solid unit hypercube :math:`[0, 1]^d`
     - Straight-line distance; optionally *periodic*, as if the cube were
       tiled, so points near opposite faces count as close. A periodic box
       is the flat torus, the natural domain for angles and phases.
   * - Ball
     - A point in the solid unit ball, the interior of the hypersphere
     - Straight-line distance
   * - Sphere
     - A unit vector, or direction: a point on the hypersphere, the surface
       of the ball
     - The angle between two directions
   * - Simplex
     - Nonnegative coordinates that sum to 1: a mixture, or a composition
     - Straight-line distance
   * - Grassmannian
     - A :math:`k`-dimensional subspace through the origin of
       :math:`d`-dimensional space
     - The principal angles between two subspaces, combined into the
       *chordal distance* :math:`\sqrt{\sum_i \sin^2 \theta_i}`

A ball is solid; the hypersphere is its surface. In two dimensions they are a
disk and a circle. A *hyperplane*, in contrast, is a flat sheet one dimension
down, such as all the points orthogonal to a vector. It is infinite, so it
cannot be sampled uniformly on its own, but the ball or the directions within
it can.

A simplex is the simplest solid shape in each dimension: a line segment, a
triangle, a tetrahedron, and so on, with one more corner than its dimension.
The standard simplex has its corners on the axes, at :math:`(1, 0, 0)`,
:math:`(0, 1, 0)` and :math:`(0, 0, 1)` in three dimensions, which makes it
the space of *mixtures*. Blending three ingredients, each corner is a pure
ingredient, the middle of an edge is a 50/50 blend of two, and a recipe of
50%, 30% and 20% is the point :math:`(0.5, 0.3, 0.2)` inside the triangle.
Every valid recipe lies in the simplex, and every point of the simplex is a
valid recipe. The same holds for anything that must add up to a whole:
compositions of an alloy, weights of a portfolio, or the probabilities of a
set of outcomes. These weights are also a point's *barycentric coordinates*
with respect to the simplex's corners. A cube cannot stand in for it, since most points of a cube
do not add up to 1.

A sample of a subspace is returned as an orthonormal basis, but which basis is
arbitrary: rotating it within the subspace gives the same sample. Likewise, a
line through the origin meets the hypersphere at two opposite points, which
are the same sample. So spacing subspaces evenly is not the same as spacing
their basis vectors evenly; distances must compare whole subspaces.

Every domain is named by its *ambient* dimension, the number of coordinates
each point has. Its *intrinsic* dimension, the number of directions one can
move within it, can be smaller: the directions in three dimensions form a
two-dimensional surface, and the simplex in three dimensions is a triangle.

The design of samply 1.0
------------------------

samply 1.0 is organized by these three choices. Each strategy is one
function, and each domain is one small object, so that every strategy works
on every domain where it makes sense:

.. code-block:: python

   import samply

   samply.poisson_disk(100, samply.Ball(3))
   samply.cvt(500, samply.Sphere(10))
   samply.sobol(256, samply.Simplex(4))
   samply.uniform(20, samply.Grassmannian(5, 2))
   samply.cvt(40, samply.Sphere(3).orthogonal_to([1, 1, 1]))

Domains
~~~~~~~

A domain is an immutable object holding its parameters, such as its dimension,
and answering a few questions about itself. Strategies only ever ask these
questions; they never check which domain they were given. Any object that
answers them is a domain, so new domains need no changes to samply.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Member
     - Answers
   * - ``dimension``, ``manifold_dimension``
     - Its ambient and intrinsic dimensions
   * - ``volume``
     - Its volume, or area, in its intrinsic dimension
   * - ``uniform(count, rng)``
     - Independent uniform random points
   * - ``embed(points)``
     - Coordinates in which straight-line distance is the domain's distance,
       and ``period``, where distances wrap around
   * - ``project(points)``
     - The nearest points of the domain, for points that have left it
   * - ``from_cube(points)`` (optional)
     - A map from the unit cube into the domain that keeps uniform points
       uniform

samply has five primitive domains, ``Box``, ``Ball``, ``Sphere``, ``Simplex``
and ``Grassmannian``, and two ways to build new domains from them:

* ``domain.orthogonal_to(vector)`` keeps only the part of a ball, sphere or
  Grassmannian orthogonal to a vector: the ball, directions or subspaces of a
  hyperplane;
* ``domain.transform(matrix, offset)`` applies a linear map to a box, ball,
  sphere or Grassmannian: an ellipsoid is a transformed ball, and a box of any
  size is a transformed unit box. A sphere only takes maps that keep angles,
  since any other would crowd uniform points where it squeezes the sphere, and
  subspaces only rotations and reflections, which keep their bases
  orthonormal.

Strategies
~~~~~~~~~~

Every strategy is called as ``strategy(count, domain, *, rng=None, ...)``. It
returns an array of ``count`` points, shaped ``(count, dimension)``, or
``(count, dimension, k)`` for subspaces.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Strategy
     - Needs from the domain
   * - ``uniform``
     - ``uniform``
   * - ``lhs``, ``halton``, ``sobol``
     - ``from_cube``
   * - ``poisson_disk``
     - ``uniform``, ``embed``, ``manifold_dimension`` and ``volume``
   * - ``cvt``
     - ``uniform``, ``embed`` and ``project``
   * - ``latinized_cvt``, ``grid``
     - A ``Box``: both are defined by the cube's coordinates

When a domain cannot answer what a strategy needs, the strategy raises a
``TypeError`` naming what is missing. For example, the Grassmannian has a map
from the cube only for lines and hyperplanes, since how best to spread a
low-discrepancy sequence over subspaces of other ranks is an open question, so
``sobol`` on those is an error.

Randomness and density
~~~~~~~~~~~~~~~~~~~~~~

* Every strategy takes ``rng``: a seed or a :class:`numpy.random.Generator`.
  The same ``rng`` gives the same points. The one exception is ``grid``, which
  has nothing random in it and is asked for by points per axis rather than a
  count.
* Every strategy reserves a ``density`` argument. samply 1.0 is uniform
  only, and each strategy will accept densities when it supports them. This
  is not the same change for every strategy: random sampling needs a way to
  draw from the density; a CVT weights its centroids, but its points then
  follow the density raised to :math:`d / (d + 2)`, so the weights must
  correct for that (Du, Faber and Gunzburger); Poisson disk sampling lets its
  spacing grow where the density is low (Yuksel); and Latin hypercubes and
  low-discrepancy sequences only follow a density easily when its
  coordinates are independent.

From samply 0.x
~~~~~~~~~~~~~~~

Every sampler of samply 0.x has a counterpart in 1.0, or a reason it was
dropped. The strategies take ``rng`` in place of NumPy's global random state
and of ``seed``.

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - samply 0.x
     - samply 1.0
   * - ``hypercube.<strategy>(count, d)``
     - ``<strategy>(count, Box(d))``
   * - ``hypercube.poisson_disk(count, d)``
     - ``poisson_disk(count, Box(d, periodic=True))``
   * - ``ball.<strategy>(count, d)``
     - ``<strategy>(count, Ball(d))``
   * - ``directional.<strategy>(count, d)``
     - ``<strategy>(count, Sphere(d))``
   * - ``subspace.grassmannian(count, d, k)``
     - ``uniform(count, Grassmannian(d, k))``
   * - ``subspace.orthogonal_ball(v, count, sampler=s)``
     - ``s(count, Ball(len(v)).orthogonal_to(v))``
   * - ``subspace.orthogonal_directional(v, count, sampler=s)``
     - ``s(count, Sphere(len(v)).orthogonal_to(v))``
   * - ``hypercube.grid(count, d)``
     - ``grid(Box(d), per_axis=n)``, with ``n ** d`` points
   * - ``hypercube.halton(count, d, seed=s)``, likewise ``sobol``
     - ``halton(count, Box(d), rng=s)``: the same points for the same seed
   * - ``hypercube.normal``, ``hypercube.multimodal`` and ``shape.*``
     - ``datasets.*``: test data, drawn at random
   * - ``nullspace`` and ``subspace.orthogonalize``
     - Dropped: linear algebra rather than sampling; see
       :func:`scipy.linalg.null_space` and :func:`numpy.linalg.qr`
   * - ``verbose`` of the CVT samplers
     - Dropped: progress is logged at DEBUG on ``samply.strategies``

What samply does not do
-----------------------

samply builds on other libraries where they already do the job well, and
does not try to replace them. Its own job is narrow: space-filling and
low-discrepancy designs, asked for by count, on domains other than the box,
through one interface. None of the libraries below offers that; outside it,
they are often the better choice.

**Sampling a box?**
   `scipy.stats.qmc`_ may be all you need. It has the Sobol', Halton and Latin
   hypercube designs samply uses underneath, Poisson disk sampling by radius,
   and measures of discrepancy. `PyDOE`_ adds classical designs (factorials,
   Box-Behnken, central composite, optimized Latin hypercubes), and `SALib`_
   the designs for sensitivity analysis.

**Following a distribution?**
   `chaospy`_ and `OpenTURNS`_ map low-discrepancy and Latin hypercube designs
   onto almost any probability distribution. Until samply's ``density``
   arrives, use them for non-uniform designs.

**Working with manifolds?**
   `geomstats`_ models spheres, Grassmannians, rotations and many more, with
   their distances and random points, but no space-filling or low-discrepancy
   designs. :mod:`scipy.stats` draws random directions, rotations and points
   of the simplex, and `healpy`_ gives HEALPix, the standard near-uniform
   grids on the 2-sphere.

**Mixtures?**
   `PyDOE`_ has the classical structured designs on the simplex, including
   constrained ones.

**Polytopes?**
   Domains bounded by linear constraints, :math:`Ax \le b`, are sampled
   uniformly by random walks in `hopsy`_, `volesti`_ and `BoTorch`_.

**Meshes and huge point clouds?**
   `Open3D`_ (by sample elimination, as samply does) and
   `point-cloud-utils`_ sample triangle meshes, at scales samply is not built
   for. samply runs on NumPy and SciPy, and is comfortable from a handful up
   to around a hundred thousand points.

samply also does not handle discrete or categorical variables, or mixes of
them with continuous ones.

.. _scipy.stats.qmc: https://docs.scipy.org/doc/scipy/reference/stats.qmc.html
.. _PyDOE: https://pydoe.github.io/pydoe/
.. _SALib: https://salib.readthedocs.io/
.. _chaospy: https://chaospy.readthedocs.io/
.. _OpenTURNS: https://openturns.github.io/openturns/latest/
.. _geomstats: https://geomstats.github.io/
.. _healpy: https://healpy.readthedocs.io/
.. _hopsy: https://modsim.github.io/hopsy/
.. _volesti: https://github.com/GeomScale/volesti
.. _BoTorch: https://botorch.readthedocs.io/en/latest/utils.html
.. _Open3D: https://www.open3d.org/docs/release/python_api/open3d.geometry.TriangleMesh.html
.. _point-cloud-utils: https://fwilliams.info/point-cloud-utils/

References
----------

* **CVT**: Q. Du, V. Faber and M. Gunzburger, "Centroidal Voronoi
  tessellations: applications and algorithms", *SIAM Review* 41(4), 1999.
* **Latinized CVT**: V. Saka, M. Gunzburger and J. Burkardt, "Latinized,
  improved LHS, and CVT point sets in hypercubes", *International Journal of
  Numerical Analysis and Modeling* 4(3-4), 2007.
* **Latin hypercube sampling**: M. D. McKay, R. J. Beckman and W. J. Conover,
  "A comparison of three methods for selecting values of input variables in
  the analysis of output from a computer code", *Technometrics* 21(2), 1979.
* **Halton sequence**: J. H. Halton, "On the efficiency of certain
  quasi-random sequences of points in evaluating multi-dimensional
  integrals", *Numerische Mathematik* 2, 1960.
* **Sobol' sequence**: I. M. Sobol', "On the distribution of points in a cube
  and the approximate evaluation of integrals", *USSR Computational
  Mathematics and Mathematical Physics* 7(4), 1967. Scrambling: A. B. Owen,
  "Randomly permuted (t,m,s)-nets and (t,s)-sequences", in *Monte Carlo and
  Quasi-Monte Carlo Methods in Scientific Computing*, Springer, 1995.
* **Poisson disk sampling by sample elimination**: C. Yuksel, "Sample
  elimination for generating Poisson disk sample sets", *Computer Graphics
  Forum* 34(2), 2015, https://doi.org/10.1111/cgf.12538.
* **Spacing subspaces**: J. H. Conway, R. H. Hardin and N. J. A. Sloane,
  "Packing lines, planes, etc.: packings in Grassmannian spaces",
  *Experimental Mathematics* 5(2), 1996.
* **Sampling subspaces uniformly**: Shusen Liu's EuroVis paper on the
  Grassmannian, Section 3.1 (Uniform Sampling),
  http://www.sci.utah.edu/~shusenl/publications/EuroVis-Grassmannian.pdf.
