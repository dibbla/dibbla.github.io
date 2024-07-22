---
title: "Diffusion Family: Score Matching Langevin Dynamics"
date: 2024-07-15T22:00:37+08:00
draft: false
categories:
- Diffusion Models
- Notes
tags:
- Generative Models
- Diffusion Models
- Score Matching
---

> References:
>
> [Tutorial on Diffusion Models for Imaging and Vision](https://arxiv.org/abs/2403.18103) by Stanley Chan


## Basics of Langevin Dynamics

Unlike DDPM, which models the generative model as a hidden variable model with $x_{1:T}$ as the hidden variables, score-matching models, while deeply linked to DDPM, starts from a sampling view and later concerns about the distribution we sampled from. Let's start with an assumption that we have a distribution $p(x)$ that we can sample from, and this distribution is exactly the distribution we want (say, the image distribution of a cat).

The Langevin Dynamics saples data from an iterative procdure, with $t=1,2,3,...,T$:
$$
x_{t+1} = x_t + \tau \nabla_x \log p(x_t) + \sqrt{2\tau}z,\quad z\sim \mathcal{N}(0, I)
$$

If ignored the noise term $\sqrt{2\tau}z$, the Langevin Dynamics is exactly the gradient decent of the log-likelihood of the data. The decent direction $\nabla_x \log p(x_t)$ makes the data converge to distribution $p(x)$.

Another way to think of this is to consider the $x$ to be a peak of a hill (like the tip of a Gaussian distribution), and the $\nabla_x \log p(x_t)$ is the force that pushes the $x$ to the bottom of the hill. So the Langevin Dynamics is equivalent to:
$$
x^\star = \argmax_x \log p(x)
$$

**Notice** that the distribution is fixed, but we move around with $x$ to find the peak of the distribution. 

After we have the regular gradient decent, we add a noise with fixed step size $\sqrt{2\tau}z$ to the $x$ to make the sampling go around and oscillate around the peak. In this view, Langevin dynamics is stochastic gradient decent.

## Stein's Score Function
In the previous section, the distribution $p(x)$ is assumed to be fixed. Now we parametrize the distribution with a parameter $\theta$, and the distribution becomes $p_\theta(x)$.

The Stein's score function is defined as:
$$
s_\theta(x) \triangleq \nabla_x \log p_\theta(x)
$$

Do not confuse with ordinary score function which is about $\theta$:
$$
s_x(\theta) = \nabla_\theta \log p_\theta(x)
$$

Now we call Stein's score function as the score function. 

The score function is the gradient w.r.t. $x$. It is a vector field, and we can see from a 2-D example:
$$
\nabla_x \log p\_\theta(x) = \begin{bmatrix}
    \frac{\partial}{\partial x_1}\log p\_\theta(x) \\\\
    \\\\
    \frac{\partial}{\partial x_2}\log p\_\theta(x)
\end{bmatrix}
$$

## Score Matching
Recall Stein's score function $s_\theta(x) = \nabla_x \log p_\theta(x)$. We actually have no access to the true distribution $p_\theta(x)$, and that's exactly what we want when training generative models.

While many ways can be used to build an approximation to the true distribution, we introduce denoising score matching.

We optimize the following objective:
$$
J_{\text{DSM}}(\theta) \triangleq \mathbb{E}\_{x, x'\sim q(x,x')}\left[\frac{1}{2}\|s_\theta(x) - \nabla_x \log p_\theta(x|x')\|^2\right]
$$

> **Question: Why such objective *matches* socres? How does it help with estimating $\theta$?**
> 
> See the next section :sunglasses:

where we can understand $x'$ as a constructed variable which has a joint distribution with $x$. In diffusion models' context, it is a noisy version of the original data.

For Gaussian process of $x$, that $q(x|x') = \mathcal{N}(x|x', \sigma^2 I)$, we let $x = x' + \sigma z$, and the objective becomes:
$$
\begin{aligned}
    \nabla_x \log q(x|x') &= \nabla_x \log \frac{1}{(\sqrt{2\pi\sigma^2})^d}\exp\left(-\frac{1}{2\sigma^2}\|x-x'\|^2\right) \\\\
    &= \nabla_x \left(-\frac{d}{2}\log(2\pi\sigma^2) - \frac{1}{2\sigma^2}\|x-x'\|^2\right) \\\\
    &= -\frac{1}{\sigma^2}(x-x')\\\\
    &= -\frac{z}{\sigma^2}
\end{aligned}
$$

Substitute this into the objective, we have:
$$
J_{\text{DSM}}(\theta) = \mathbb{E}\_{q(x')}\left[\frac{1}{2}\|s\_\theta(x' + \sigma z) + \frac{z}{\sigma^2}\|^2\right]
$$

## Answer to the Question
Up in the previous section, we employed the denoising score matching objective to estimate $\theta$, where the distribution $p_\theta(x)$ is implemented as a neural network. However, readers might wonder why such objective can help us estimate $\theta$.

The answer is that the objective is equivalent to minimizing the other explicit score matching objective. Consider several datapoints $x_1, x_2, ..., x_n$, we can write the kernel density estimation as:
$$
q(x) = \frac{1}{M}\sum^M_{m=1}\frac{1}{h}K(\frac{x-x_m}{h})
$$

where $K$ is the kernel function, and $h$ is the bandwidth. One example of kernel function is the Gaussian kernel:
$$
K(x) = \frac{1}{\sqrt{2\pi}}\exp(-\frac{1}{2}x^2)
$$

While kernel density estimation is not what we concerned the most, $q(x)$ we construct is **at best** an approximation to the true distribution $p(x)$. Although $p(x)$ is never accesible, we can learn score $s_\theta(x)$ based on $q(x)$. This gives explicit score matching objective:
$$
J_{\text{ESM}}(\theta) = \mathbb{E}\_{x\sim q(x)}\left[\frac{1}{2}\|s_\theta(x) - \nabla_x \log p_\theta(x)\|^2\right]
$$

Once we well-trained the network $s_\theta$, we can replace it in the Langevin Dynamics to sample $x_{t+1} = x_t + \tau s_\theta(x_t) + \sqrt{2\tau}z$. The sample process leads to the underlying distribution $p(x)$.

By P. Vincent's work, *A connection between score matching and denoising autoencoders*, there exists a connection between denoising score matching and explicit score matching. The denoising score matching objective is equivalent to the explicit score matching objective, up to a constant term. This means that the denoising score matching objective can help us estimate $\theta$.