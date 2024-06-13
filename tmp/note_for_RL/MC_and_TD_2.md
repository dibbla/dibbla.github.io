---
title: "RL note 5: More on Model-free Prediction"
date: 2023-05-18T07:17:44+08:00
draft: false
categories:
- Reinforcement Learning Note
series:
- Household RL notes
tags:
- RL
- Reinforcement Learning
- Machine Learning
- Note
---

> [Reference note from DeepMind](https://storage.googleapis.com/deepmind-media/UCL%20x%20DeepMind%202021/Lecture%205%20-%20ModelFreePrediction.pdf)

As in the RL note 4, we have seen MC and TD and got a basic idea of how they works. Now in this note, we are going to dig deeper and see how to take the advantages from both sides.

## Batch MC vs. TD
As ML guys, we love batches. In RL context, batches are not only about processing data in groups. It's also about data amount.

Tabular MC and TD converge: $v_t \rightarrow v_\pi$ as experience $\rightarrow \infty$ and $\alpha_t \rightarrow 0$. But experience are practically finite.

Consider a fixed batch of experience:
  - Episode 1: $S_{11}, A_{11}, R_{12}, ..., S_{1T_1}$
  - Episode K: $S_{K1}, A_{K1}, R_{K2}, ..., S_{KT_K}$

Repeatedly sampling each episode $k \in [1, K]$ and apply MC or TD(0), can be seen as sampling from an empirical model.

Let's have a toy example. We have 2 states and no discounting. We have 8 episodes in total:
<center>

**1.** A,0 B,0 		**2.** B,1 		

**3.** B,1 		**4.** B,1

**5.** B,1 		**6.** B,1 			

**7.** B,1 **8.** B,0

</center>

Now the interesting thing is $v(A)$ and $v(B)$. How do we do this? There might be multiple answers. The first one is, A goes to B and B transits to 0 or 1.
<center>

```mermaid
graph LR;
A--R=0, 100%-->B
B--R=1, 75%-->id1(Terminal 1)
B--R=0, 25%-->id2(Terminal 2)
```
</center>

This is going to give the result $v(A)=0.75$, $v(B)=0.75$.

Alternatively, we can have another model. We've seen state A once and it's zero. So, what about $v(A)=0$, $v(B)=0.75$. This is also a reasonable guess. As you can see here, the limited dataset can result in different prediction. 

MC converges to the **best mean-squared fit for the observed returns**:
$$\sum_{k=1}^{K} \sum_{t=1}^{T_k} \left(G_{k,t} - v(S_{k,t})\right)^2$$
In the AB example, MC gives $v(A) = 0$.

TD converges to the solution of the **maximum likelihood** Markov model, given the data. The solution to the empirical MDP $(S, A, \hat{p}, \gamma)$ that best fits the data.

In the AB example: $\hat{p}(S_{t+1} = B | S_t = A) = 1$, and therefore $v(A) = v(B) = 0.75$.

To further conclude what we see, we say:
- TD exploits Markov property
	- Can help in fully-observable environments
- MC does not exploit Markov property
	- Can help in partially-observable environments

With finite data, or with function approximation, the solutions may differ.

## Multi-Step Update
TD uses value estimates which might be inaccurate (bad initial value estimate), and the information backpropagtes slowly. MC information propagates faster, but the updates are noisier. So we can kinda try to get in-between! That is multi-step update.

Consider the following n-step returns for n = 1, 2, ∞:

- n = 1 (TD):

$$G^{(1)}\_t = R_{t+1} + \gamma v(S_{t+1})$$

- n = 2:

$$G^{(2)}\_t = R_{t+1} + \gamma R_{t+2} + \gamma^2 v(S_{t+2})$$

- n = ∞ (MC):

$$G^{(\infty)}\_t = R_{t+1} + \gamma R_{t+2} + \ldots + \gamma^{T-t-1} R_T$$

In general, the n-step return is defined by:
$$G^{(n)}\_t = R_{t+1} + \gamma R_{t+2} + \ldots + \gamma^{n-1} R_{t+n} + \gamma^n v(S_{t+n})$$

Multi-step temporal-difference learning:
$$v(S_t) \leftarrow v(S_t) + \alpha \left( G^{(n)}\_t - v(S_t) \right)$$

How do we understand this? One possible way to understand is, we use the real reward for several step, and we decide: "it is time" and we bootstrap.

<center>
<img src=https://dibbla.space/bed/joplin/random_walk.png width=450>
</center>

As can be seen from the figure, carefully chosen parameters are necessary. TD (n=1) can work with larger learning rate, while MC(n goes large) cannot due to the variance. MC can perform better with smaller learning rate while TD has bias harming the performances.

## Mixed Multi-Step Returns
Multi-step return gives a in-between solution. But can we have even *softer* version of it? We can do this by loosen the restrictions of using bootstrap.

Multi-step returns bootstrap on one state, $v(S_{t+n})$:
$$G^{(n)}\_t = R_{t+1} + \gamma G^{(n-1)}\_{t+1},$$
while $n > 1$, continue and we do this by keeping subtract 1 from $n$.
$$G^{(1)}\_t = R_{t+1} + \gamma v(S_{t+1}),$$ 
truncate & bootstrap.

You can also bootstrap a little bit on multiple states:
$$G^\lambda_t = R_{t+1} + \gamma \left((1-\lambda) v(S_{t+1}) + \lambda G^\lambda_{t+1}\right)$$
This gives a weighted average of n-step returns:
$$G^\lambda_t = \prod_{n=1}^{\infty} (1 - \lambda) \lambda^{n-1} G^{(n)}\_t$$
(Note: $\sum_{n=1}^{\infty} (1 - \lambda) \lambda^{n-1} = 1$).

See, this is a even softer version!

$$G^\lambda_t = R_{t+1} + \gamma \left((1 - \lambda) v(S_{t+1}) + \lambda G^\lambda_{t+1}\right)$$

Special cases:
- TD:
	- $$G^{\lambda=0}\_t = R_{t+1} + \gamma v(S_{t+1})$$
- MC:
	- $$G^{\lambda=1}\_t = R_{t+1} + \gamma G_{t+1}$$

We can compare this mixed multi-step return with regular multi-step resturn, but it's hard to find precise correspondence. Intuition can be $\frac{1}{1 - \lambda}$ is the 'horizon'. For example, when $\lambda = 0.9$, it is approximately equivalent to $n = 10$.

## Conclusion
- Multi-step returns have benefits from both TD and MC
- Bootstrapping can have issues with bias
- Monte Carlo can have issues with variance
- Typically, intermediate values of n or λ are good (e.g., n = 10, λ = 0.9)