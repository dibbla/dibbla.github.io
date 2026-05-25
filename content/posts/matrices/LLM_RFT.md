+++
date = '2025-12-26T19:37:13-08:00'
draft = true
title = 'On LLM reinforcement fine-tuning'
author = 'Yinggan'
+++

It has only been three years, yet the field of LLMs has shifted dramatically, reshaping the entire landscape of AI and machine learning. The release of ChatGPT in late 2022 ([OpenAI, 2022](https://openai.com/blog/chatgpt)) brought attention back to Proximal Policy Optimization ([Schulman et al., 2017](https://arxiv.org/abs/1707.06347)), which was considered the core component for optimizing conversational ability. However, people soon found PPO computationally expensive, leading to the derivation of more convenient methods like DPO ([Rafailov et al., 2023](https://arxiv.org/abs/2305.18290)) and SimPO ([Meng et al., 2024](https://arxiv.org/abs/2405.14734)) throughout 2023 and 2024. 

Then, in September 2024, OpenAI o1 ([OpenAI, 2024](https://openai.com/index/learning-to-reason-with-llms/)) was released, followed quickly by its "follower," DeepSeek R1, in early 2025 ([DeepSeek-AI et al., 2025](https://arxiv.org/abs/2501.12948)). Now, writing this post on Christmas 2025, I want to discuss the ideas behind LLM reinforcement learning—or, to be more precise, reinforcement fine-tuning (RFT).

## A review on policy gradient
Today's RFT is relatively constrained to a limited scope. To get a closer look on RFT, it is important that we look at the original policy gradient.

We consider a Markove decision process (MDP). We have state, action and reward of each timestep $t$ as $s_t\in S$, $a_t \in A$ and $r_t \in \mathbb{R}$, with learning objective of accumulated reward $\mathbb{E}[\sum_{t=0}^{T-1} r_{t+1}]$. We take the undiscounted finite-horizon reward here but it is the same for discounted infinite-horizon reward.

<center>
<img src="/posts/matrices/llm_rft/pg.svg" width=50%>
</center>

We are going to optimize a parametrized policy, $\pi_\theta$ along the reward landscape, i.e
$$
\theta_{k+1} \leftarrow \theta_k + \alpha \nabla_\theta J(\pi_\theta) |_{\theta_k}
$$

where the later term is the policy gradient. This gradient term can be easily derived in three steps.

Denote the whole trajectory as $\tau$,
$$
\begin{aligned}
    P(\tau|\theta) & = P_{\text{initial state}}(s_0) \prod_{t=0}^T P(s_{t+1}|s_t, a_t)\pi_\theta(a_t|s_t) \\\\
    \log P(\tau|\theta) & = \log P_{\text{initial state}}(s_0) +  \sum_{t=0}^T (\log P(s_{t+1}|s_t, a_t) + \log \pi_\theta(a_t|s_t))
\end{aligned}
$$

We take the gradient w.r.t $\theta$, so we have
$$
\begin{aligned}
    \nabla \log P(\tau|\theta) & = \nabla_\theta \sum_{t=0}^T \log \pi_\theta(a_t|s_t) \\\\
                               & = \sum_{t=0}^T \nabla \log \pi_\theta(a_t|s_t) \\\\
\end{aligned}
$$

Then we consider the rewards of each trajectory $\tau$, $R(\tau) = \sum_{t=0}^{T-1} r_{t+1}$, the gradient to *climb up* over reward landscape becomes
$$
\begin{aligned}
    \nabla_\theta J(\pi_\theta) & = \nabla_\theta \mathbb{E}\_{\tau\sim \pi_\theta}[R(\tau)] \\\\
    & = \nabla_\theta \sum_{\tau} P(\tau|\theta) R(\tau) \quad \text{expand expectation over possible } \tau \\\\
    & = \sum_{\tau} \nabla_\theta P(\tau|\theta) R(\tau) \\\\
    & = \sum_{\tau} P(\tau|\theta) \nabla_\theta \log P(\tau|\theta) R(\tau) \quad \text{log trick} \\\\
    & = \mathbb{E}\_{\tau\sim \pi_\theta}[\nabla_\theta \log P(\tau|\theta) R(\tau)] \quad \text{it happens to be an expectation form} \\\\
    & = \mathbb{E}\_{\tau\sim \pi_\theta}[\sum_{t=0}^T \nabla \log \pi_\theta(a_t|s_t) R(\tau)]
\end{aligned}
$$

We can estimate this policy gradient by sampling multiple $\tau$. Basically, this is the simpliest form of policy gradient, and how we optimize a policy over a reward function. While this vanilla policy gradient is good, it is from last century and have be developed into many of variants. 

## Variants of policy gradient
In general, there are 2 families of improvements (and algorithms connecting both sides).

### General form of $R(\tau)$
*The first family of variants* considers the term $R(\tau)$ in original policy gradient. Improvements include introducing a baseline, having advantage functions or having a critic involved. In this direction, we consider a more general form of policy gradient
$$
\mathbb{E}\_{\tau\sim \pi_\theta}[\sum_{t=0}^T \nabla \log \pi_\theta(a_t|s_t) \Phi_t]
$$

We can easily extend this general form. For example, we previously consider the total reward of the trajectory, now we can consider the reward-to-go, $\Phi_t=G_t=\sum_{i=t}^{T}r_i$. In actor-critic framework where we learned a value function or q-function, we can have $\Phi_t=q_\pi(s_t,a_t)$ which gives 
$$
\mathbb{E}\_{\tau\sim \pi_\theta}[\sum_{t=0}^T q_\pi(s_t,a_t) \nabla \log \pi_\theta(a_t|s_t)]
$$

The use of a baseline helps significantly reduce the variance of the gradient estimator. This is best illustrated by the "all-positive-reward" scenario. Consider a case where all rewards are positive: an agent receives $+100$ for picking up a cube, $+80$ for gripping it, and $+50$ simply for doing nothing. Because every outcome is positive, a standard policy gradient would try to increase the likelihood of all actions, merely by different magnitudes. To address this, we introduce a baseline $b(s_t)$—a scalar dependent only on the state, not the action—and optimize based on the advantage $A(s_t, a_t) = G_t - b(s_t)$. 

In our example, if we set the baseline $b(s_t) = 75$, the update becomes discriminative: picking up the cube ($100-75 = +25$) and gripping it ($80-75 = +5$) are encouraged, while doing nothing ($50-75 = -25$) is effectively punished. 

Recall that the variance of a random variable $X$ is $\text{Var}(X) = \mathbb{E}[X^2] - (\mathbb{E}[X])^2$. Since the expected gradient ($\mathbb{E}[X]$) is unchanged by the baseline, minimizing variance is equivalent to minimizing the second moment $\mathbb{E}[X^2]$.

$$\mathbb{E} \left[ (\nabla_\theta \log \pi_\theta(a_t|s_t) (G_t - b))^2 \right]$$

If $b$ is close to $G_t$, the term $(G_t - b)$ becomes small, significantly reducing the magnitude of the squared term. The idea of baselines later leads to the ideas of GRPO and other RFT methods.

### Better policy update
The second family of variants focuses on protecting the policy from destructive updates (e.g. very aggresive update). In conventional supervised learning, we move in the parameter space with a clear guidance in the loss landscape (through gradient descent). However, the policy in RL in traveling in a reward landscape, which is of *zero-th order* guidance. In this case, a small change in policy parameter space can lead to significant change in policy space (distribution of $\pi$). There is a mismatch: we can tune the parameter space, but we actually care about the behavior space.

First-order optimizers like SGD or Adam assume that the parameter space is Euclidean—meaning, if we change the weights $\theta$ by a small Euclidean distance $\|\Delta \theta\|^2 < \epsilon$, the model's output will change by a similarly small amount. But it is not the case for RL. A small step in parameter space $\delta\theta$ might result in a massive jump in the policy's probability distribution $\pi_\theta$, where the agent behave very differently, collects bad data, and because RL is trained on its own data, it never recovers.

To fix this, we have to measure step size not by how much the policy's behavior changes.

<center>
<img src="/posts/matrices/llm_rft/policy_change.svg" width=65%>
</center>

One classical idea is natural policy gradient (NPG). In NPG, we use *Fisher Information Matrix* to measure the behavior. Consider a Gaussian policy parameterized by mean $\mu$ and standard deviation $\sigma$, i.e. $\pi(\cdot|s)=\mathcal{N}(\mu, \sigma^2\mathbb{I})$. Changing $\mu$ from $0 \to 1$ when $\sigma=10$ is a tiny shift; the distributions overlap almost entirely. Changing $\mu$ from $0 \to 1$ when $\sigma=0.01$ is a massive leap; the distributions become completely disjoint. 

Euclidean distance in parameter space ($\Delta \mu$) was the same, but the distance in probability space (KL Divergence) was vastly different. The Fisher Information Matrix captures this sensitivity. Formally, for a policy $\pi_\theta$:

$$F(\theta) = \mathbb{E}\_{\tau \sim \pi_\theta} \left[ \nabla_\theta \log \pi_\theta(\tau) \nabla_\theta \log \pi_\theta(\tau)^T \right]$$

It tells us how much the probability distribution changes as we tune the parameters. In NPG, we follow the natural gradient:

$$\Delta \theta \propto F^{-1} \nabla_\theta J(\pi_\theta)$$

If the policy is very sensitive to parameter changes, $F$ is large, so $F^{-1}$ shrinks the update step. If the policy is stable, it allows for larger steps.

Later in Trust Region Policy Optimization (TRPO, [Schulman et al., 2015](https://arxiv.org/abs/1502.05477)) formalizes this by enforcing a hard constraint. We want to maximize rewards subject to the constraint that the new policy stays within a "Trust Region" of the old policy, measured by KL Divergence:

$$\max_\theta \mathbb{E} \left[ \frac{\pi_\theta(a|s)}{\pi_{\text{old}}(a|s)} A^{\pi_{\text{old}}}(s,a) \right] \quad \text{s.t.} \quad \mathbb{E}[D_{KL}(\pi_{\text{old}} || \pi_\theta)] \le \delta$$

where $A(\cdot)$ is the advange we mentioned in the previous section, and such objective bridges the idea of "general form of $R(\tau)$" and the "better policy update".

This constraint mathematically guarantees monotonic improvement, as proven in Theorem 1 of the paper:

$$\text{Let }\alpha=D_{\text{TV}}^{\text{max}}(\pi_\text{old}, \pi_{new}). \text{ Then: }
\eta(\pi_\text{new})\geq L_{\pi_\text{old}}(\pi_\text{new})-\frac{4\epsilon \gamma}{(1-\gamma)^2}\alpha^2$$

Roughly speaking, this theorem says: The actual performance $\eta$ will be at least as good as our local approximation $L$, minus a penalty term proportional to how much the policy changed ($\alpha^2$). If we keep the change $\alpha$ small, the penalty is negligible, and we can safely climb the hill of reward.

But TRPO is complicated to implement, and we more appreciate the simpler (and working) version. So in Proximal Policy Optimization (PPO, [Schulman et al., 2017](https://arxiv.org/abs/1707.06347)), OpenAI people proposed a version with surrogate objective that is much simpler and performs on par with TRPO. The core innovation of PPO is to replace the complex KL constraint with a clipping objective function. We will elaborate more on this in later sections. One thing to notice is that PPO lays in the core of later InstructGPT ([Ouyang et al., 2022](https://arxiv.org/abs/2203.02155)).

## Moving RL settings to LLM RFT
While in many popular DRL implementations (robotics, Atari games, chess etc.), people adopt MDP formulation and expect longer horizon, LLM can be seen as both (1) token-level MDP and (2)reponse-level bandit.


### Token-level MDP
In this view, we treat the LLM as an agent navigating a text world one step at a time.
* **State ($s_t$):** The context window, containing the prompt and all tokens generated so far.
* **Action ($a_t$):** The selection of the next token from the vocabulary.
* **Transition:** Deterministic append (the next state is simply $s_t + a_t$ by token appending).

## Common RFT methods


## Pretraining shackles and subspaces


## SFT and rejection sampling


## Cite
