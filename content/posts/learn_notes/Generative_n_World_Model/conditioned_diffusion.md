---
title: "Diffusion Family: Classifier Guided Diffusion Models"
date: 2024-07-11T21:54:18+08:00
draft: true
categories:
- Diffusion Models
- Notes
tags:
- Generative Models
- Diffusion Models
- Guided Diffusion
---

We have talked about DDPM, which generates samples from Gaussian noises. But here is the problem, the samples are not conditioned on any information, thus cannot be controlled. In this post, we will talk about how to condition the diffusion models on some information, which is called classifier guided diffusion models.

We will start with the basic one, the classifier guided diffusion model. 

### Classifier Guided Diffusion Model
