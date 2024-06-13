---
title: "RL note 4: First Glance at Model-free Prediction"
date: 2023-05-16T07:24:49+08:00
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

$$
\gdef\Exp{\mathbb{E}}
$$
> [Reference note from DeepMind](https://storage.googleapis.com/deepmind-media/UCL%20x%20DeepMind%202021/Lecture%205%20-%20ModelFreePrediction.pdf)


Let's do a quick recap:
- Reinforcement learning is the science of learning to make decisions
- Agents can learn a policy, value function and/or a model
- The general problem involves taking into account time and consequences
- Decisions affect the reward, the agent state, and environment state

In the previous notes, we have already know how to **solve** a known MDP. Recall that by saying "solve a MDP", we are dedicated to find the optimal value function and we can use it for optimal policy. This is done by dynamic programming.

In this note, we moved to a unknown MDP context. We are going to **estimate** the value in such situation.

## First Galnce at the Monte-Carlo Algorithms
The first idea is Monte-Carlo. That means we can use samples when we don't have access to the model (so we don't know the transition mechanism). In addition, if we are directly sampling episodes, it is called Monte-Carlo (MC) method.

We can first take a look at the multi-armed bandit case. Remember, we now have single state (or no state). We choose 1 action and get the reward. For each action, **average** reward samples:
$$q_t(a) = \frac{\sum_{i=0}^t \mathcal{I}(A_i=a)R_{i+1}}{\mathcal{I}(A_i=a)}\approx \Exp[R_{t+1}|A_t=a]=q(a)$$

Equivalently, $\forall a\neq A_t$:
$$q_{t+1}=q_t(A_t) + \alpha_t(R_{t+1}-q_t(A_t))$$
$$q_{t+1}(a)=q_t(a)$$
with $\alpha_t=\frac{1}{\sum_{i=0}^t\mathcal{I}(A_i=a)}$. Notice that we use $R_{t+1}$ to denote the reward obtained after taking action $A_t$.

We now moved to *Bandits with States*, so we have different states in bandit, while the episode is still one-step long. This is called contextual bandit, where actions have no impact on long-term consequences and we don't care about state transitions.

The goal we are going to estimate is:
$$q(s,a)=\Exp[R_{t+1}|S_t=s,A_t=a]$$

How are we going to do this? Before addressing this problem, we first look at the **value function approximation**. 

## Value Function Approximation
So far we have mostly considered value function as lookup tables:
- Every state $s$ has an entry $v(s)$.
- Or every state-action pair $(s, a)$ has an entry $q(s, a)$.

However, with large MDPs:
  - There are too many states and/or actions to store in memory.
  - It is too slow to learn the value of each state individually.
  - Individual states are often not fully observable.

To address these challenges, we can use value function approximation methods. These methods allow us to learn an approximate value function $\hat{v} (s, \mathbf{w})$ or $\hat{q}(s, a, \mathbf{w})$ using a set of parameters $\mathbf{w}$. For example, the neural network can be an approximator. The goal is to find the set of parameters that minimizes the difference between the approximate value function and the true value function.

We can use function approximation to estimate the value function of a policy $\pi$ or the optimal value function $v^\*$. We approximate the value function using a set of parameters $\mathbf{w}$:

$$\hat{v}\_w(s) \approx v_{\pi}(s),\ (\text{or }v^\*(s))$$

$$\hat{q}\_w(s, a) \approx q_{\pi}(s, a),\ (\text{or }q^\*(s, a))$$

We update the parameters $\mathbf{w}$ using Monte Carlo (MC) or Temporal Difference (TD) learning. The goal is to find the set of parameters $\mathbf{w}$ that minimize the difference between the true value function and the estimated value function. We can then generalize the learned function to unseen states, allowing us to estimate the value of states that were not seen during training, which is even better!

When the environment state is not fully observable, we can use the agent state to estimate the value function. We define the agent state as a function of the previous agent state, action, and observation: 
$$S_t = u_{\omega}(S_{t-1}, A_{t-1}, O_t)$$
where $\omega$ is a set of parameters (typically $\omega \in \mathbb{R}^n$). We might consider the reward is part of the $O_t$.

From now on, we will denote the agent state as $S_t$. In the simplest case, we can think of $S_t$ as just the current observation: $S_t = O_t$. However, in more complex cases, $S_t$ may be a vector inside the agent that summarizes relevant information about the environment state. Note that we are not discussing how to learn the agent state update at this point. It might help understanding to consider $S_t$ as an observation.

Let's have a linear function example. We can represent the state by a feature vector: 

$$x(s) = [ x_1(s) \cdots x_m(s) ]^T$$

where $x : S \rightarrow \mathbb{R}^m$ is a fixed mapping from the agent state (e.g., observation) to features. We can use shorthand notation: $x_t = x(S_t)$, where $S_t$ is the current agent state. Examples of features in various domains include: Distance of a robot from landmarks. It can be learnable feature mapping, but just don't worry about it now.

We can approximate the value function by a linear combination of features: 
$$v_w(s) = w^{\top} x(s) = \sum_{j=1}^{n} x_j(s) w_j$$
The objective function, or "loss," is quadratic in $w$ (assume we know $v_\pi$ for example):
$$L(w) = \mathbb{E}\_{S\sim d}[(v_{\pi}(S) - v_w(S))^2]$$
Stochastic gradient descent can be used to find the global optimum. The update rule is simple:
$$\Delta w = \alpha(v_{\pi}(S_t) - v_w(S_t)) x_t$$
where $\alpha$ is the step size, and $x_t$ is the feature vector at time $t$.

## Monte-Carlo with Contextual Bandit
We can approximate the Q-value function with a parametric function, such as a neural network. We can use the mean squared error loss:
$$L(w) = \frac{1}{2}\mathbb{E}[(R_{t+1} - q_w(S_t, A_t))^2]$$
The gradient update rule is:
- $w_{t+1} = w_t - \alpha \nabla_{w_t} L(w_t)$ 
- $w_{t+1} = w_t + \alpha(R_{t+1} - q_{w_t}(S_t, A_t))\nabla_{w_t}q_{w_t}(S_t, A_t)$

We can sample this to get a stochastic gradient update (SGD). The tabular case is a special case where we only update the value in cell $[S_t, A_t]$.

As you can see, this is only for approximate average reward in a bandit case. What about sequential decision making?


## Monte-Carlo with Sequential Decision Making
Goal: learn $v_\pi$ from episodes of experience under policy $\pi$.

$$S_1, A_1, R_2, \ldots, S_k \sim \pi$$

The return is the total discounted reward (for an episode ending at time $T > t$):

$$G_t = R_{t+1} + \gamma R_{t+2} + \cdots + \gamma^{T-t-1} R_T$$

The value function is the expected return:

$$v_\pi(s) = \mathbb{E} [G_t | S_t = s, \pi]$$

We can just use **sample average return** instead of expected return. We call this **Monte Carlo policy evaluation**.

## Monte Carlo with Blackjack
Let's take a look at the Blackjack game.

**States (200 of them):**
- Current sum (12-21)
- Dealer’s showing card (ace-10)
- Do I have a “useable" ace? (yes-no)

**Actions:**
- Stick: Stop receiving cards (and terminate)
- Draw: Take another card (random, no replacement)

**Rewards for stick:**
- +1 if sum of cards > sum of dealer cards
- 0 if sum of cards = sum of dealer cards
- -1 if sum of cards < sum of dealer cards

**Rewards for draw:**
- -1 if sum of cards > 21 (and terminate)
- 0 otherwise

**Transitions:** Automatically draw if sum of cards < 12.

How do we estimate the Blackjack with MC? We play a full episode with a given policy (stick if >17 otherwise draw). Given each state, we have a value function $v_w(s)$ to be updated. And we run the SGD on it using MSE loss on the prediction error.

<center>
<img src=https://dibbla.space/bed/joplin/MC_blackjack.png width=350>
</center>

It works.

But when episodes are long, learning can be slow, as we have to wait until an episode ends before we can learn and return can have high variance.

## Temporal Difference Learning
First we recall the Bellman equation family:
Bellman equations:
$$v_\pi(s) = \mathbb{E} [R_{t+1} + \gamma v_\pi(S_{t+1}) | S_t = s, A_t \sim \pi(S_t)]$$
Approximate by iterating:
$$v_{k+1}(s) = \mathbb{E} [R_{t+1} + \gamma v_k(S_{t+1}) | S_t = s, A_t \sim \pi(S_t)]$$
We can sample this!
$$v_{t+1}(S_t) = R_{t+1} + \gamma v_t(S_{t+1})$$
This is likely quite noisy - better to take a small step (with parameter $\alpha$):
$$v_{t+1}(S_t) = v_t(S_t) + \alpha_t (R_{t+1} + \gamma v_t(S_{t+1}) - v_t(S_t))$$
where the right-hand side $R_{t+1} + \gamma v_t(S_{t+1})$ is the **TD target**.

Recall: prediction setting is to learn $v_\pi$ online from experience under policy $\pi$. We might take a look at how TD is different form MC and how they work in term of math expression.

- Monte-Carlo:
	- Update value vn(St) towards sampled return Gt:
  $$v_{n+1}(S_t) = v_n(S_t) + \alpha(G_t - v_n(S_t))$$
- Temporal-difference learning:
	- Update value $v_t(S_t)$ towards estimated return $R_{t+1} + γv(S_{t+1})$:
  $$v_{t+1}(S_t) \leftarrow v_t(S_t) + \alpha \cdot (R_{t+1} + \gamma v_t(S_{t+1}) - v_t(S_t))$$
  	- And $R_{t+1} + \gamma v_t(S_{t+1}) - v_t(S_t)$ is called TD-error, $\delta_t$

Very similar to learn a value function, we can also apply the same idea to **action values** as following. First we update value $q_t(S_t, A_t)$ towards estimated return $R_{t+1} + γq(S_{t+1}, A_{t+1})$:
$$q_{t+1}(S_t, A_t) \leftarrow q_t(S_t, A_t) + \alpha \cdot \delta_t$$
where $\delta_t = R_{t+1} + \gamma q_t(S_{t+1}, A_{t+1}) - q_t(S_t, A_t)$ is called the TD error.

This algorithm is known as **SARSA**, because it uses $(S_t, A_t, R_{t+1}, S_{t+1}, A_{t+1})$.

## Bootstrapping & Sampling
At this point, we can see the difference between DP, MC and TD (left to right).

<center>
<img src=https://dibbla.space/bed/joplin/DP_MC_TD.png width=850>
</center>

**Bootstrapping**: update involves an estimate (Use its own value)
- MC does not bootstrap
- DP bootstraps
- TD bootstraps

**Sampling**: update samples an expectation
- MC samples
- DP does not sample
- TD samples

## Advantages and Disadvantages of MC vs.TD
It is some sort of Variance/Bias Tradeoff. Let's look at their strength and weaknesses.

TD can learn before knowing the final outcome, learn online after every step while MC must wait until end of episode before return is known. TD can learn from incomplete sequences while MC can only learn from complete sequences. TD works in continuing (non-terminating) environments while MC only works for episodic (terminating) environments.

TD is independent of the temporal span of the prediction so it can learn from single transitions. However, MC must store all predictions (or states) to update at the end of an episode. 

But TD needs reasonable value estimates to make reasonable update.

From a Variance/Bias Tradeoff perspective, MC return $G_t = R_{t+1} + \gamma R_{t+2} + \dots$ is an unbiased estimate of $v_\pi(S_t)$, and TD target $R_{t+1} + \gamma v_t(S_{t+1})$ is a biased estimate of $v_\pi(S_t)$ (unless $v_t(S_{t+1}) = v_\pi(S_{t+1})$).

But the TD target has lower variance:
- Return depends on many random actions, transitions, rewards
- TD target depends on one random action, transition, reward

In some cases, TD can have irreducible bias. And when world is partially observable, MC would implicitly account for all the latent variables. 
The function to approximate the values may fit poorly. In the tabular case, both MC and TD will converge: $v_t \rightarrow v_{\pi}$.