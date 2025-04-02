---
title: "Diffusion Relative: Transfer Learning in Diffusion Models"
date: 2024-09-15T16:17:37-08:00
draft: true
categories:
- Diffusion Models
- Notes
tags:
- Generative Models
- Diffusion Models
- Score Matching
- Transfer Learning
- Domain Adaptation
---

This blog, as you might see, not part of our *diffusion family* series, is a note I summurize during preparation for an incoming project. I will just call it diffusion relative😂. I would discuss more from the perspective of image-to-image transfer/style transfer instead of general transfer learning. I guess it's also important to share some of my insights from my Internship as a CV Engineer at [Meitu Inc.](https://www.meitu.com/en/).


## Common Style Transfer/Image-to-Image Transfer Methods in Practice
**LoRA**, low-rank adaptation is one of the most fundamental method for transfer. It makes lots of sense. LoRA trys to mimic the behavior of model fine-tuned on target domain, and it works well as that is what we want. If we have that budget to do whole paramter fine-tuning/training, we would not bother to do transfer learning. However, it's not always the case. We might have limited data, limited budget, or limited time.

But LoRA actually has several issues. It takes some time to train when having a new target domain. It requires some sort of clean dataset. It is bad for style-transfer, in an image-to-image manner. This is what we call as *invalid style*. This problem is annoying as the model with LoRA works well when prompt with a natural language prompt, but it fails when we feed it with a picture. One reason for this is that the model lacks the ability to **understand image conditions**, and it's actually never trained on an image-to-image manner.

While LoRA requires training, **adapter**-based methods are much easier to use. It's like a plug-and-play module. It's easy to train, and it's easy to use. It's also easy to understand.

One of the most popular method to use is **IP-Adapter**, which is already in the huggingface's diffusers library.