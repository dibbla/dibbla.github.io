---
title: "About"
date: 2022-06-27T19:59:08+08:00
lastmod: 2026-12-20
draft: false
omit_toc: true  # hide the floating TOC sidebar (see layouts/_default/single.html)
---


## Hi I am Yinggan!

I am a researcher, engineer and self-proclaimed artist. I am working on foundation models for robots at [XPENG](https://www.xpeng.com/) Robotics. 

<center>
<img src="/site/new-portrait.png" width=170 style="border-radius: 20px;">
</center>

Research-wise, I am currently working on Large Language Models, especially on its reasoning ability and different properties. I am also broadly interested in the domain of automatic scientific discovery, robotics, reinforcement learning and human-AI interaction. 

I work closely with [Xin Qiu](https://vsonicv.github.io/), [Prof. Risto Miikkulainen](https://www.cs.utexas.edu/~risto/) and other amazing folks from [Cognizant AI Lab](https://www.cognizant.com/us/en/services/ai/ai-lab) on various research topcis related to LLM, evolution algorithms and the sciences behind. I also worked with [Prof. Di Luo](https://diluo28.github.io/diluo.github.io/) on *LLM for Science*.

I was with [Meitu](https://www.meitu.com/en/) and [CFI](https://en.centuryfrontier.com/). I got my MS in Compute Science from [UCLA](https://samueli.ucla.edu/) and my BEng in Computer Engineering from [CUHKSZ](https://www.cuhk.edu.cn/en) where I work closely with [Prof. Baoxiang Wang](https://bxiangwang.github.io/).

<!-- </br> -->

---

## Research

### Evolution Strategy for LLM, sometimes better than RFT

{{< paper
  title="Quantized Evolution Strategies: High-precision Fine-tuning of Quantized LLMs at Low-precision Cost"
  authors="<u>Yinggan Xu</u>, Kajetan Schweighofer, Risto Miikkulainen, Xin Qiu"
  venue="ICLR 2027"
  link="https://arxiv.org/abs/2602.03120"
>}}
- Yes — you can train your quantized model even further at inference cost.
- QES extends ES to post-training of quantized LLMs. With frugal memory at low-precision inference levels, it achieves a high-precision optimization trajectory in quantized parameter space. 
  
  [@Github](https://github.com/dibbla/Quantized-Evolution-Strategies) · [@ArXiv](https://arxiv.org/abs/2602.03120) · [@Linkedin](https://www.linkedin.com/posts/xin-qiu-4a5ba0116_if-your-hardware-can-run-inference-a-quantized-activity-7440362073299169281-r6-4?utm_source=share&utm_medium=member_desktop&rcm=ACoAAECVqmsB0Tg6st10BtgzsiXAduTMowptr6k)
{{< /paper >}}

{{< paper
  title="Evolution Strategies at Scale: LLM Fine-Tuning Beyond Reinforcement Learning"
  authors="Xin Qiu, Yulu Gan, Conor F. Hayes, Qiyao Liang, <u>Yinggan Xu</u>, Roberto Dailey, Elliot Meyerson, Babak Hodjat, Risto Miikkulainen"
  venue="ICML 2026"
  link="https://arxiv.org/abs/2509.24372"
>}}
- ***First paper*** on ES as a powerful alternative to reinforcement learning for LLM post-training. [@ArXiv](https://arxiv.org/abs/2509.24372)
- Contributed a 10x faster implementation for LLM ES. [@Github](https://github.com/VsonicV/es-fine-tuning-paper) · [@X(Twitter)](https://x.com/realVsonicV/status/1982817137887473801?s=20)
{{< /paper >}}


### AI for Science / LLM Agent

{{< paper
  title="PhySense: Principle-Based Physics Reasoning Benchmarking for Large Language Models"
  authors="<u>Yinggan Xu</u>*, Yue Liu*, Zhiqiang Gao, Changnan Peng, Di Luo"
  venue="NeurIPS 2025 AI4S Workshop"
  link="https://openreview.net/forum?id=x07GLQSThp"
>}}
- 500+ physics problems evaluating LLMs' capability of applying physics principles and bypassing complex & costly reasoning.
- Shorter version at [@NeurIPS2025 AI4S Workshop](https://openreview.net/forum?id=x07GLQSThp).
{{< /paper >}}

{{< paper
  title="Advancing AI-Scientist Understanding: Multi-Agent LLMs with Interpretable Physics Reasoning"
  authors="<u>Yinggan Xu</u>, Hana Kimlee, Yijia Xiao, Di Luo"
  venue="ICML 2025 MAS Workshop"
  link="https://arxiv.org/abs/2504.01911"
>}}
- Multi-agent LLM framework for interpretable physics reasoning.
{{< /paper >}}

### Reinforcement Learning and Robot Learning

{{< paper
  title="Interactive Imitation Learning"
  authors="<u>Yinggan Xu</u>"
>}}
- Teach robots skills by intervention. [Some cool video demo @ Google Drive](https://drive.google.com/file/d/1L8PbT-cnGc_BLFBbLfxHtrztp1Uma-Ds/view?usp=sharing&usp=embed_facebook)
{{< /paper >}}

{{< paper
  title="Provably Efficient Convergence of Primal-Dual Actor-Critic with Nonlinear Function Approximation"
  authors="Jing Dong, Li Shen, <u>Yinggan Xu</u>, Baoxiang Wang"
  venue="AAMAS 2023"
  link="https://arxiv.org/abs/2202.13863"
>}}
- Convergence guarantees for primal-dual actor-critic methods under nonlinear function approximation.
{{< /paper >}}

<!-- </br> -->

---

## About this blog

I learned a lot from people's blog, and I would like to share some of my thoughts in case they can help others. This is the initial thought of maintaining this blog, or personal website.

Also in this era of powerful LLMs, I guess it is good to have some cognitive burden on the human side to make sure my brain is still functioning.

I wrote most of my technical contents in English and literary things in Chinese.