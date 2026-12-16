Theory
======

This page explains the ideas samply is organized around, so that the module
and function names, and the gaps between them, make sense. For practical
advice on which sampler to use, see :doc:`choosing`.

What samply is for
------------------

samply generates sets of points for exploring, testing and visualizing
functions and algorithms. Typical uses are:

* designs of computer experiments: where to run a simulation, or evaluate a
  model, when each run is expensive;
* sets of directions to search or look along, or subspaces to project data
  onto;
* test data with a known shape, such as a shell with a hole in it, for
  checking that an analysis finds that shape. This is a side feature: the
  core of samply is placing points.

Three independent choices
-------------------------

Every set of points samply makes comes from three choices, which can be made
independently of each other.

**Domain**
   Where the points may lie: a cube, a ball, the directions in some number of
   dimensions, the subspaces of a space, or a shape such as a shell.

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
   :widths: 22 33 45

   * - Domain
     - What a point is
     - Distance
   * - Hypercube
     - A point in the solid unit cube :math:`[0, 1]^d`
     - Straight-line distance; optionally *wrapped*, as if the cube were
       tiled, so points near opposite faces count as close
   * - Ball
     - A point in the solid unit ball, the interior of the hypersphere
     - Straight-line distance
   * - Directions
     - A unit vector: a point on the hypersphere, the surface of the ball
     - The angle between two directions
   * - A hyperplane's ball or directions
     - A point of the ball, or a direction, orthogonal to a given vector
     - As for the ball or the directions, one dimension down
   * - Subspaces (the Grassmannian)
     - A :math:`k`-dimensional subspace through the origin of
       :math:`d`-dimensional space
     - The principal angles between two subspaces, combined into the
       *chordal distance* :math:`\sqrt{\sum_i \sin^2 \theta_i}`

So :mod:`samply.ball` samples the solid interior, and
:mod:`samply.directional` samples the hypersphere, its surface. A ball in two
dimensions is a disk, and the hypersphere is a circle.

A sample of a subspace is returned as an orthonormal basis, but which basis is
arbitrary: rotating it within the subspace gives the same sample. Likewise, a
line through the origin meets the hypersphere at two opposite points, which
are the same sample. So spacing subspaces evenly is not the same as spacing
their basis vectors evenly; distances must compare whole subspaces.

How a domain is defined: mapped or carved
------------------------------------------

There are two general ways to put points into a domain, given points from a
simple one such as the unit cube.

**Mapped.**
   A function carries points from the cube into the domain. If the function
   keeps areas in proportion (it is *measure-preserving*), uniform points stay
   uniform, and the strategies that only make sense in a cube, such as Latin
   hypercubes and the Halton and Sobol' sequences, carry over.
   :func:`ball.sobol() <samply.ball.sobol>` works this way.

   But a map is like a texture stretched over a surface: where it stretches,
   points spread apart, and where it squeezes, they bunch up. Densities can be
   corrected afterward, but spacing cannot. For example, any star-shaped
   domain, one where every point can see a center, is the ball with each ray
   stretched to the boundary. The more unevenly the rays stretch, the worse
   the spacing.

**Carved.**
   The domain only needs an *inside test*, plus a simple shape around it.
   Candidate points are drawn in the simple shape, and those outside the
   domain are thrown away (*rejection*). This keeps independent random
   sampling exact, and Poisson disk sampling keeps its quality: it only needs
   candidates inside the domain and the domain's volume, which the share of
   candidates kept estimates. CVT works too, as long as points that leave a
   non-convex domain are pulled back in.

   Carving loses the guarantees of the cube-only strategies, and it can be
   costly: the share of candidates kept is the domain's volume over the
   simple shape's, which collapses for thin domains in high dimensions. Only
   about 0.25% of the 10-dimensional cube lies inside its ball, for example.

A domain can offer either or both. A strategy uses the map when there is one,
and falls back to carving otherwise.

.. plot::
   :caption: The same 150 Poisson disk points, in the unit disk (left) and
      mapped into a smaller flower-shaped domain by stretching each ray and
      evening out the angles (middle). The map keeps the points uniform, but
      squeezes them together in the lobes and the notches between them. On the
      right, Poisson disk points carved from the flower directly stay evenly
      spaced.

   import theory_pictures
   theory_pictures.mapped_vs_carved()

What each strategy needs from a domain
--------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Strategy
     - Needs from the domain
   * - Independent random
     - A uniform random draw (by a map or by carving)
   * - Stratified (LHS, grid)
     - A measure-preserving map from the cube
   * - Low-discrepancy (Halton, Sobol')
     - A measure-preserving map from the cube
   * - Poisson disk
     - A uniform random draw, the domain's dimension and volume, and its
       distance (with wrapping, where it applies)
   * - CVT
     - A uniform random draw, its distance, and a way to project a centroid
       back into the domain (for directions, scaling it to unit length; for
       subspaces, taking the nearest subspace)

Not every pair is useful. A Latin hypercube only means something through a
map from the cube, where each coordinate has its own intervals. How best to
map a low-discrepancy sequence onto subspaces is an open question. The
space-filling strategies need the least from a domain, so they work almost
everywhere.

Density
-------

Uniform is the default density. Other densities, such as a Gaussian, a
mixture of Gaussian clusters, or noise around a curve, are useful as test
data, and for designs that should put more points where the action is.

Random sampling handles any density that can be drawn from. Space-filling
strategies extend to non-uniform densities too: a CVT can weight each
region's centroid by the density (Du, Faber and Gunzburger), and Poisson disk
elimination can let its spacing grow where the density is low (Yuksel). Both
give well-spaced points that still follow the density.

What samply offers today
------------------------

.. list-table::
   :header-rows: 1
   :stub-columns: 1
   :widths: 20 16 22 18 24

   * - Domain
     - Random
     - Stratified
     - Low-discrepancy
     - Space-filling
   * - Hypercube
     - :func:`~samply.hypercube.uniform`
     - :func:`~samply.hypercube.lhs`, :func:`~samply.hypercube.grid`,
       :func:`~samply.hypercube.latinized_cvt`
     - :func:`~samply.hypercube.halton`, :func:`~samply.hypercube.sobol`
     - :func:`~samply.hypercube.cvt`, :func:`~samply.hypercube.poisson_disk`,
       :func:`~samply.hypercube.latinized_cvt`
   * - Ball
     - :func:`~samply.ball.uniform`
     - --
     - :func:`~samply.ball.sobol`
     - :func:`~samply.ball.cvt`, :func:`~samply.ball.poisson_disk`
   * - Directions
     - :func:`~samply.directional.uniform`
     - --
     - --
     - :func:`~samply.directional.cvt`,
       :func:`~samply.directional.poisson_disk`
   * - A hyperplane's ball
     - :func:`~samply.subspace.orthogonal_ball`
     - --
     - through ``sampler``
     - through ``sampler``
   * - A hyperplane's directions
     - :func:`~samply.subspace.orthogonal_directional`
     - --
     - --
     - through ``sampler``
   * - Subspaces
     - :func:`~samply.subspace.grassmannian`
     - --
     - --
     - --
   * - Shells
     - :func:`~samply.shape.shell`, :func:`~samply.shape.concentric_shells`
     - --
     - --
     - --

"Through ``sampler``" means the function takes any sampler of its domain, one
dimension down, through its ``sampler`` argument.

The other functions are densities rather than domains:
:func:`~samply.hypercube.normal` and :func:`~samply.hypercube.multimodal` are
Gaussian densities in the cube, and :func:`~samply.shape.cross`,
:func:`~samply.shape.curve` and :func:`~samply.shape.stripes` are noise around
lines and curves. All of them are drawn at random, as test data.

Where this is heading
---------------------

samply 1.0 will be organized by these three choices, so that every strategy
works on every domain where it makes sense, and new domains, such as any shape
with an inside test, get every strategy at once. The empty cells above are
that work.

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
