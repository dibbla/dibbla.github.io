+++
date = '2026-01-23T23:07:10-07:00'
lastmod = '2026-01-23T10:35:56-07:00'
draft = true
title = 'The unified view on flow-matching models'
author = 'Yinggan'
+++

This post is serving as a short introduction to flow-matching models, theory foundamentals and variants. The post is heavily built on several tutorials:

1. An Introduction to Stochastic Differential Equations Version 1.2 by Lawrence C. Evans, [@Link](https://e-l.unifi.it/pluginfile.php/976794/mod_resource/content/1/Evans.pdf)
2. Flow Matching Guide and Code by Yaron Lipman et al, [@ArXiv](https://arxiv.org/abs/2412.06264)
3. An Introduction to Flow Matching and Diffusion Models by Peter Holderrieth & Ezra Erives, [@ArXiv](https://arxiv.org/abs/2506.02070)
4. A Unified View of Score-Based and Drifting Models by Chieh-Hsin Lai et al, [@ArXiv](https://arxiv.org/abs/2603.07514)

I re-learned flow-matching to focus more on the math-grounded intuitions by writing this blog/scribe. Some intuitions might be different from other scribes of flow matching.

## Build a simplest flow matching model
Flow matching models have been the dominant paradigm in recent advancement of image generation (Stable Baselines, Flux), video generation (SeedDance), robot learning (Diffusion Policy) and more. It has been proven to model high-dimentional targets very well.

Generative modeling is generating new samples from the target domain (for example, generating a new image that has a cat means a new sample in cat-image domain). It usually (but not always) start from a easy-to-sample distribution like Gaussian distribution, and transform it into the target domain defined by training data.

<!-- definition -->
Mathematically speaking, we can say flow matching trains a neural network $u_t^\theta$ by regressing it onto the conditional expectation $u_t(x)=\mathbb{E}[\dot{X_t}|X_t=x]$ where $X_t$ is a hand-designed interpolation between a noise sample $X_0$ and a data sample $X_1$. Integrating the ODE $\dot{x}=u_t^\theta(X)$ from $t=0$ to $t=1$ then transport the noise law $p$ to the data law $q$.

Given this definition, the intuition is that you have a guiding direction that push a partical to move, and the force is very precise and the partical check upon it every single step and it follows the direction and finally arrive a place where the likelihood of being a cat image is high.

Then three questions remain:
1. What is a possible interpolation from noise to data? Can we have any example?
2. How is the interpolation help us to set the loss / training objective to train the neural network? How about the interpolation example we have?
3. How to prove that it works?

### A possible interpolation
An **interpolation** is a rule that, for each pair $(X_0,X_1)$ with $X_0\sim p$ (noise), $X_1\sim q$ (data), builds a continuous bridge $X_t$ with $X_0$ at $t{=}0$ and $X_1$ at $t{=}1$. The simplest family is affine:
$$
X_t = \alpha_t X_1 + \beta_t X_0, \qquad \alpha_0{=}0,\ \alpha_1{=}1,\quad \beta_0{=}1,\ \beta_1{=}0,
$$

The canonical linear (conditional-OT) choice is $\alpha_t=t,\ \beta_t=1-t$:
$$
X_t = tX_1 + (1-t)X_0 .
$$

Geometrically, it is a straight line from the noise sample to the data sample, traversed at constant speed. 

Since we need the conditional probability that provides the velocity informations for any instant, we can derive the conditional probability. This one is easy as the starting point is a guassian and the end point is $x_1$.
$$
X_t \mid X_1=x_1 \sim\ \mathcal N\big(t x_1,\ (1-t)^2 I\big),
$$

In other words, you can call it as a conditional probability path $p_t(\cdot | x_1)$.

### How to derive a loss from the interpolation?
Take the derivative of $X_t = tX_1 + (1-t)X_0$ with respect to time, it becomes $\frac{d X_t}{dt} = \dot{X_t} = X_1 - X_0$. 

This is fully computable: draw a pair, and you know the velocity exactly. So you might want to regress your network onto the true field $u_t$ (i.e "FM loss"), but you can't — $u_t$ is unknown (otherwise it is the model we need). Instead you regress onto the thing you can write down:
$$
\mathcal L(\theta)=\mathbb E_{t, X_0,X_1}[u^\theta_t(X_t)-\dot X_t]^2
\xrightarrow{} \mathbb E[u^\theta_t(X_t)-(X_1-X_0)]^2 .
$$


### The multi-label problem with geometry
However, here is a problem. The velocity field only sees the current interpolant $X_t=x$, but blind to $(X_0, X_1)$ pair. For the same input $x$, it recieves many different regression targets corresponding to different labels. There are so many different noises can be mapped to $X_1$. Let's consider a simple target distribution in one-dimension: the data point has 50% chance being $+a$ and 50% chance being $-a$. We can have multiple noise-sample pair that brings the same target velocity. Consider the input $x$ to be fixed:
- If the data point is $X=a$, the if we sampled noise $X_0=\frac{x-ta}{1-t}$ results in the velocity label $\frac{a-x}{1-t}$
- If the data point is $X=-a$, the if we sampled noise $X_0=\frac{x+ta}{1-t}$ results in the velocity label $\frac{-a-x}{1-t}$

Given we are using the expected squared error loss, we have the optimal predictor predicting the mean.
$$
\mathbb E[(Y-f(X))^2] \rightarrow f^*(x) = \mathbb E[Y\mid X=x]
$$

In the context of flow matching, the "input" $X$ is the pair $(t, X_t)$ — the network sees the time and the current interpolant, and the regression target $Y$ is the per-sample velocity $\dot X_t = X_1 - X_0$. Substituting into $f^\star(x)=\mathbb E[Y\mid X=x]$ pins down the minimizer of our loss immediately:
$$
u_t^\star(x)=\mathbb E[\dot X_t \mid X_t = x]=\mathbb E[X_1 - X_0 \mid X_t = x].
$$

So what is the geometry picture here?

Plot trajectories in the $(t,x)$ plane — time on the horizontal axis, position on the vertical. For a *fixed* pair $(X_0,X_1)$, the interpolant $t\mapsto X_t=(1-t)X_0+tX_1$ traces a straight segment from $(0,X_0)$ to $(1,X_1)$, and its slope is constant:

$$
\text{slope of the segment}=\frac{dX_t}{dt}=X_1-X_0=\dot X_t .
$$

So "velocity" is literally "the slope of the line a sample rides." Now overlay the segments for *all* pairs at once: the source law $p$ scatters starting heights along the $t{=}0$ edge, the data law $q$ scatters ending heights along the $t{=}1$ edge, and every pairing draws one line between them. The strip fills with a dense sheaf of straight lines.

The network $u_t^\theta$ is a function on this strip. You hand it a location $(t,x)$ and it must return a single slope (the velocity). But a single location is pierced by many lines, and they disagree — each carries its own slope. That is the conflicting-labels problem stated geometrically: the target at $(t,x)$ is a distribution of slopes, one for each line crossing the point.

{{< diagram caption="The (t, x) strip for a bimodal target $q$ that puts equal mass on $\pm a$. Each (noise, data) pair draws one straight line from $t{=}0$ to $t{=}1$ and together they fill the strip with a sheaf. The black dot is pierced by two such lines, whose per-sample velocities (tan arrows) disagree — one aims up at $+a$, the other down at $-a$. The MSE loss forces the network to predict neither of these slopes, but their posterior-weighted average (crimson arrow): the marginal velocity $u_t^\star(x)$." >}}
<svg viewBox="0 0 640 380" xmlns="http://www.w3.org/2000/svg" class="fm-geom" role="img" aria-label="Geometry of flow matching: trajectories in the (t, x) strip cross at a point with conflicting per-sample velocities; the network learns the posterior-weighted average." preserveAspectRatio="xMidYMid meet" style="width:100%;height:auto;display:block;margin:0 auto;">
  <style>
    /* Escape the theme's global `svg { max-width: 1rem; max-height: 1rem }`
       rule (meant for inline feather icons). */
    svg.fm-geom { max-width: 480px; max-height: none; width: 100%; height: auto; display: block; margin-inline: auto; }
    .fm-geom { font-family: var(--font-family-base, system-ui, -apple-system, sans-serif); }
    .fm-geom .fm-axis-s { stroke: #343a40; }
    .fm-geom .fm-axis-f { fill: #343a40; }
    .fm-geom .fm-mut    { fill: #737373; }
    .fm-geom .fm-ref    { stroke: #d8d1c2; }
    .fm-geom .fm-tan-s  { stroke: #c9a78f; }
    .fm-geom .fm-tan-f  { fill: #c9a78f; }
    .fm-geom .fm-brn-s  { stroke: #a18072; }
    .fm-geom .fm-brn-f  { fill: #a18072; }
    .fm-geom .fm-mrg-s  { stroke: #dc143c; }
    .fm-geom .fm-mrg-f  { fill: #dc143c; }
    .fm-geom .fm-pt     { fill: #232333; stroke: #fdfaf5; }
    .fm-geom .fm-pt-lbl { fill: #232333; }
    @media (prefers-color-scheme: dark) {
      .fm-geom .fm-axis-s { stroke: #c8c8c8; }
      .fm-geom .fm-axis-f { fill: #c8c8c8; }
      .fm-geom .fm-mut    { fill: #aaaaaa; }
      .fm-geom .fm-ref    { stroke: #44464f; }
      .fm-geom .fm-mrg-s  { stroke: #50fa7b; }
      .fm-geom .fm-mrg-f  { fill: #50fa7b; }
      .fm-geom .fm-pt     { fill: #eaeaea; stroke: #232333; }
      .fm-geom .fm-pt-lbl { fill: #eaeaea; }
    }
  </style>

  <defs>
    <marker id="fm-arr-axis" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M0 0 L10 5 L0 10 z" class="fm-axis-f"/>
    </marker>
    <marker id="fm-arr-tan" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M0 0 L10 5 L0 10 z" class="fm-tan-f"/>
    </marker>
    <marker id="fm-arr-brn" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M0 0 L10 5 L0 10 z" class="fm-brn-f"/>
    </marker>
    <marker id="fm-arr-mrg" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7.5" markerHeight="7.5" orient="auto-start-reverse">
      <path d="M0 0 L10 5 L0 10 z" class="fm-mrg-f"/>
    </marker>
  </defs>

  <!-- Reference x=0 line -->
  <line x1="60" y1="180" x2="600" y2="180" class="fm-ref" stroke-width="1" stroke-dasharray="2 4"/>

  <!-- Sheaf to +a -->
  <g class="fm-tan-s" stroke-width="1.2" opacity="0.4" fill="none">
    <line x1="60" y1="48"  x2="600" y2="90"/>
    <line x1="60" y1="115" x2="600" y2="90"/>
    <line x1="60" y1="155" x2="600" y2="90"/>
    <line x1="60" y1="200" x2="600" y2="90"/>
    <line x1="60" y1="260" x2="600" y2="90"/>
    <line x1="60" y1="318" x2="600" y2="90"/>
  </g>

  <!-- Sheaf to -a -->
  <g class="fm-brn-s" stroke-width="1.2" opacity="0.4" fill="none">
    <line x1="60" y1="58"  x2="600" y2="270"/>
    <line x1="60" y1="140" x2="600" y2="270"/>
    <line x1="60" y1="180" x2="600" y2="270"/>
    <line x1="60" y1="215" x2="600" y2="270"/>
    <line x1="60" y1="255" x2="600" y2="270"/>
    <line x1="60" y1="328" x2="600" y2="270"/>
  </g>

  <!-- Two prominent trajectories through (276, 170): -->
  <!--   (60, 223) -> (600, 90) lands at +a; (60, 103) -> (600, 270) lands at -a -->
  <line x1="60" y1="223" x2="600" y2="90"  class="fm-tan-s" stroke-width="2.2"/>
  <line x1="60" y1="103" x2="600" y2="270" class="fm-brn-s" stroke-width="2.2"/>

  <!-- Axes -->
  <line x1="60" y1="340" x2="616" y2="340" class="fm-axis-s" stroke-width="1.5" marker-end="url(#fm-arr-axis)"/>
  <line x1="60" y1="346" x2="60"  y2="28"  class="fm-axis-s" stroke-width="1.5" marker-end="url(#fm-arr-axis)"/>
  <line x1="600" y1="340" x2="600" y2="346" class="fm-axis-s" stroke-width="1.5"/>

  <!-- Axis labels -->
  <text x="626" y="345" class="fm-axis-f" font-size="16" font-style="italic">t</text>
  <text x="52"  y="28"  class="fm-axis-f" font-size="16" font-style="italic" text-anchor="end">x</text>
  <text x="60"  y="362" class="fm-mut"    font-size="13" text-anchor="middle">0</text>
  <text x="600" y="362" class="fm-mut"    font-size="13" text-anchor="middle">1</text>

  <!-- Source / target labels (offset inward so they don't collide with the axis "x" label) -->
  <text x="92"  y="22" class="fm-mut" font-size="13" text-anchor="start" font-style="italic">noise p</text>
  <text x="568" y="22" class="fm-mut" font-size="13" text-anchor="end"   font-style="italic">data q</text>

  <!-- Noise sample dots at t=0 -->
  <g class="fm-mut">
    <circle cx="60" cy="48"  r="2" fill="currentColor"/>
    <circle cx="60" cy="103" r="2" fill="currentColor"/>
    <circle cx="60" cy="155" r="2" fill="currentColor"/>
    <circle cx="60" cy="223" r="2" fill="currentColor"/>
    <circle cx="60" cy="260" r="2" fill="currentColor"/>
    <circle cx="60" cy="318" r="2" fill="currentColor"/>
  </g>

  <!-- Target clusters at t=1 -->
  <circle cx="600" cy="90"  r="7" class="fm-brn-f" stroke="#fdfaf5" stroke-width="1.5"/>
  <circle cx="600" cy="270" r="7" class="fm-brn-f" stroke="#fdfaf5" stroke-width="1.5"/>
  <text x="614" y="95"  class="fm-brn-f" font-size="15" font-weight="600">+a</text>
  <text x="614" y="276" class="fm-brn-f" font-size="15" font-weight="600">−a</text>

  <!-- Per-sample velocity arrows at the crossing point (276, 170) -->
  <line x1="276" y1="170" x2="333" y2="156" class="fm-tan-s" stroke-width="3" marker-end="url(#fm-arr-tan)"/>
  <line x1="276" y1="170" x2="332" y2="188" class="fm-brn-s" stroke-width="3" marker-end="url(#fm-arr-brn)"/>

  <!-- Marginal (network-learned) velocity: posterior-weighted average -->
  <line x1="276" y1="170" x2="346" y2="166" class="fm-mrg-s" stroke-width="3.4" marker-end="url(#fm-arr-mrg)"/>

  <!-- Highlighted point -->
  <circle cx="276" cy="170" r="5.5" class="fm-pt" stroke-width="2"/>

  <!-- Annotations -->
  <text x="268" y="160" class="fm-pt-lbl" font-size="14" font-weight="600" text-anchor="end">(t, x)</text>
  <text x="339" y="143" class="fm-tan-f"  font-size="13" font-style="italic">u<tspan font-size="10" dy="3">t</tspan><tspan dy="-3">(x | +a)</tspan></text>
  <text x="338" y="206" class="fm-brn-f"  font-size="13" font-style="italic">u<tspan font-size="10" dy="3">t</tspan><tspan dy="-3">(x | −a)</tspan></text>
  <text x="354" y="172" class="fm-mrg-f"  font-size="14" font-weight="700">u<tspan font-size="11" dy="3">t</tspan><tspan font-size="15" dy="-3">⋆</tspan><tspan>(x)</tspan></text>
</svg>
{{< /diagram >}}

Which lines thread $(t,x)$? Fix the endpoint $x_1$. The constraint $x=(1-t)x_0+tx_1$ then *forces* the start, $x_0=\frac{x-tx_1}{1-t}$, so there is exactly *one* line through $(t,x)$ per choice of $x_1$. The bundle of lines through a point is indexed by the data point they aim at; *choosing a line is choosing an $x_1$.* That line's slope wrt $x_1$ is

$$
u_t(x\mid x_1)=x_1-x_0=\frac{x_1-x}{1-t}.
$$


Now apply the squared-error fact. The loss splits over inputs,

$$\mathcal L(\theta)=\mathbb E_{t\sim U[0,1],X_0\sim p,X_1\sim q}\big[\|u_t^\theta(X_t)-(X_1-X_0)\|^2\big].$$

Let's do some transformation to this loss and connect our geometry picture to the famous *marginalization trick* and the correctness of the loss.

Picking up from the last equation, we want to minimize the expected squared error over all these intersecting lines:

$$\mathcal L(\theta)=\mathbb E_{t\sim U[0,1],X_0\sim p,X_1\sim q}\big[\|u_t^\theta(X_t)-(X_1-X_0)\|^2\big]$$

Because $X_t$ is determined completely by $X_0$, $X_1$, and $t$, we can group the expectations. Instead of thinking about sampling $X_0$ and $X_1$ to find $X_t$, imagine standing at a fixed point $x$ at time $t$ and looking at all the lines that pass through you.

By the properties of expected squared error that we previously established ($f^\star(x)=\mathbb E[Y\mid X=x]$), the optimal network prediction at location $x$ and time $t$ is exactly the conditional expectation of the slopes: 

$$u_t^\star(x)=\mathbb E[\dot X_t \mid X_t = x]$$

Notice that here we are computing the expectation over all possible $(X_0, X_1)$ pairs that has the line passing $X_t=x$ (value being $x$ at the time $t$).

> **Law of Total Probability**：In probability, if you want to find the expected value of a variable $Y$ given some information $A$, but the system depends heavily on a hidden variable $Z$, you can marginalize (integrate) over all possible values of $Z$.
> The formula is:
> $$\mathbb E[Y \mid A] = \int \mathbb E[Y \mid A, Z=z] \cdot p(z \mid A) dz$$
> Read plainly: The average of $Y$ given $A$ is the weighted sum of the average of $Y$ given both $A$ and $Z$, weighted by how likely $Z$ is to happen given that we know $A$.


Now let's map our flow matching variables onto that general rule:
- The variable we want to average ($Y$) is the velocity $\dot X_t$.
- The information we currently have ($A$) is our current location and time: $X_t = x$.
- The hidden variable we want to marginalize over ($Z$) is the final destination: $X_1 = x_1$.
 
Substitute these directly into the general formula:$$\mathbb E[\dot X_t \mid X_t = x] = \int \mathbb E[\dot X_t \mid X_t = x, X_1 = x_1] \cdot p(x_1 \mid X_t = x) dx_1$$

Look closely at the first term inside the integral: $\mathbb E[\dot X_t \mid X_t = x, X_1 = x_1]$.This is asking: "What is the expected velocity if I know my current position is $x$ AND I know my exact final destination is $x_1$?" It turns out there is no randomness at all since the line is fixed by 2 points!

Because it is a known, fixed value, the expectation drops away, and we just call this the conditional vector field:

$$\mathbb E[\dot X_t \mid X_t = x, X_1 = x_1] = u_t(x \mid x_1)$$

Therefore:

$$u_t^\star(x) = \int u_t(x \mid x_1) p(x_1 \mid X_t = x) dx_1$$

Here, $u_t(x \mid x_1)$ is the slope of the single line passing through $(t,x)$ that aims at $x_1$. The term $p(x_1 \mid X_t = x)$ is the posterior probability that a particle currently at $x$ is heading toward $x_1$.

Using Bayes' theorem, we can rewrite this posterior weight as $\frac{p_t(x \mid x_1)q(x_1)}{p_t(x)}$. Substituting this in gives us the Marginal Vector Field:$$u_t^\star(x) = \int u_t(x \mid x_1) \frac{p_t(x \mid x_1)q(x_1)}{p_t(x)} dx_1$$

The beauty of the *marginalization trick* is that you do not need to compute that complex integral during training. The loss function equivalence proves that matching the intractable marginal field is mathematically identical (up to a constant) to matching the easily computable conditional fields.

If we expand the loss function $\mathcal L(\theta)$ and complete the square with the marginal vector field $u_t^\star(x)$, the cross-terms magically collapse:

$$\mathcal L(\theta) = \mathbb E_{t, p_t(x)} \big[ \|u_t^\theta(x) - u_t^\star(x)\|^2 \big] + C$$

Where $C$ is a constant independent of $\theta$. This means regressing onto the individual straight lines (the conditional fields) is a *stochastic estimator* for regressing onto the weighted average of all lines (the marginal field). The network automatically learns to predict the Bayes-optimal average slope.


### Flow matching loss is actually valid

So far, we have established two things:
1. We know the individual straight lines perfectly map individual noise points to individual data points.
2. We know our cheap MSE loss forces the neural network to predict the averaged (marginal) vector field: $u_t^\star(x)$.

But here is the million-dollar question: 

<center>
Just because $u_t^\star(x)$ is the mathematical average of the straight lines, how do we know that moving particles along this average actually generates the correct data distribution $q(x)$? 
</center>

What if the "average" velocity vectors just smear the probability mass into a useless blur? This is where the **Continuity Equation** steps in. It is the physics guarantee that the average works.

Mathematically, it looks like this:

$$\frac{\partial p_t(x)}{\partial t} + \nabla \cdot (p_t(x) u_t(x)) = 0$$

In plain English, it says: "The change in probability density at a specific spot over time is exactly equal to the amount of probability flowing in minus the amount flowing out." Particles cannot teleport, appear out of nowhere, or be destroyed. If the density $p_t(x)$ goes up, it is because the vector field $u_t(x)$ pushed particles into that space. Authors of flow matching proved that the marginal density $p_t(x)$ and the marginal vector field $u_t^\star(x)$ perfectly satisfy the global Continuity Equation.

Because $p_t(x)$ and $u_t^\star(x)$ satisfy the continuity equation, it mathematically guarantees that if you start with noise $p_0(x)$ and let it flow along the average vector field $u_t^\star(x)$, the fluid will perfectly mold into the exact intermediate densities $p_t(x)$, and will perfectly land on the true data distribution $q(x)$ at $t=1$. No mass is lost, and no mass is flushed into void.

## Generalizing to other models
In the previous section we discussed one of the possible form of flow matching interpolation (draw a line and run at constant speed). Of course we can have different implementations of the interpolation.

## Other views on flow matching: Langevin, Euclidean

## Score, diffusion and the SDE side

## Sampling tricks for flow matching models

## Guidance and conditional generation

## Beyond $\mathbb R^d$ - other kinds of generation

## Score as universal currency

## Appendix & Proofs