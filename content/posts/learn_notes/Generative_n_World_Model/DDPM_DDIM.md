---
title: "Diffusion Family: DDPM and DDIM"
date: 2024-06-13T22:47:52+08:00
draft: true
categories:
- Diffusion Models
- Notes
tags:
- Generative Models
- Diffusion Models
- DDPM
- DDIM
- Diffusion Models
---

$$
\gdef\xt{\mathbf{x}_t}
\gdef\x{\mathbf{x}}
\gdef\normal{\mathcal{N}}
$$

This note is the first part of my series of diffusion models, which includes DDPM and DDIM. The note will mainly focus on the basic concepts and important math, with a code implementation open-sourced. This note is not written for beginners with no idea about generative models, but for those who have some basic knowledge about generative models and want to dive into diffusion models.

## DDPM: Denoising Diffusion Probabilistic Model
It is a little bit cliché but illustrative: the diffusion models learn to generate data out of noise by multi-step denoising process. It takes 2 phases to train a DDPM model: the forward process and the backward process.

### Forward Process
For the forward process, we define it as a Gaussian process, where we gradually add noise into data (mostly image).

The formula goes:
$$
q(\mathbf{x}_t \vert \mathbf{x}\_{t-1}) = \mathcal{N}(\mathbf{x}_t; \sqrt{1 - \beta_t} \mathbf{x}\_{t-1}, \beta_t\mathbf{I}) \quad
q(\mathbf{x}\_{1:T} \vert \mathbf{x}_0) = \prod^T\_{t=1} q(\mathbf{x}_t \vert \mathbf{x}\_{t-1})
$$

A easier way to understand this Gaussian process would be replacing some of the original data with noise, each step with a certain proportion. The formula is 

$$\xt=\sqrt{1-\beta_t}\x_{t-1} + \sqrt{\beta_t}\normal(0,I)$$ 

The formula provide a *nice* property that we can actually sample $\xt$ at **any** timestep without repeat the process.

Let $\alpha_t=1-\beta_t$ and $\bar{\alpha_t}=\prod^t_{i=1}\alpha_i$:


(*) means merging 2 Gaussian: $\normal(0,\sigma_1 I) \text{ merge } \normal(0,\sigma_2 I) = \normal(0,(\sigma_1^2 + \sigma_2^2) I)$.

