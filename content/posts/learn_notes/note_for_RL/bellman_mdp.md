---
title: "RL note 2: MDP and Dynamic Programming"
date: 2023-01-09T13:24:16+08:00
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

In the last note, we have seen the bandit setting and several methods to be used. Now we are exploring the full MDP (more than single state) and see what we can do about it. We are going to discuss:
1. Formalize the problem in full sequential problem
2. Methods used given the true model is given, which are called dynamic programming

As RL note 0 & 1, this note follows the structure and content from DeepMind 2021 RL series. In the [Lecture 3](https://youtu.be/zSOMeug_i_M), Diana Borsa includes many examples and it would be great if readers can watch them and have a hands-on experience.

## MDPs
As we have seen in the [RL note 0](https://dibbla.space/posts/learn_notes/note_for_rl/basics/#what-is-reinforcement-learning), there is an interaction between the agent and the world. For now, we would take a simpler assumption that the environment is fully observable. So, the current state contains all relevant information required. Almost all different RL problems can be formalized as MDP:
- Optimal control deals with continuous MDP
- POMDP can be converted to MDP
- Bandit is MDP with single state

Now we look at the definition of the MDP:
> **Definition 1**: A Markov Decision Process is a tuple $(S,A,p,\gamma)$, where $S$ is the set of all states, $A$ is the set of all possible actions, $p(r,s'|s,a)$ is the joint probability of a reward $r$ and the next state $s'$, given a state $s$ and action $a$. $\gamma$ is the discount factor to balance immediate & future rewards.

Some may find the tuple without involving $r$ to be strange. Actually, we have second, equivalent definition:
> **Definition 2**: A Markov Decision Process is a tuple $(S,A,p,r,\gamma)$, where $S$ is the set of all states, $A$ is the set of all possible actions, $p(s'|s,a)$ is the probability of transitioning into $s'$ given $s$ and $a$. $r:S\times A\rightarrow\mathbb{R}$ is the **expected** reward, achieved on a transition starting in $(s,a)$. So $r=\mathbb{E}[R|s,a]$. And $\gamma$ is still the discount factor.

MDP has the so-called Markov Property that *the future is independent of the past given present*.

> **Markov Property**: Consider a sequence of random variables, $[S_t]\_{t\in\mathbb{N}}$, indexed by time. A state $s$ has the Markov property for state $s'\in S$: $p(S_{t+1}=s'|S_t=s) = p(S_{t+1}=s|h_{t-1},S_t=s)$, for all possible histories.

In MDP, all states are assumed to have Markov property. Once you now the current state, the history can be "thrown away".

## Clean Robot Example
- Consider a robot that cleans soda cans
- **Two states:** **high** battery charge or **low** battery charge
- **Actions:** {**wait**, **search**} in **high**, {**wait**, **search**, **recharge**} in **low**
- Dynamics may be stochastic: $1-\alpha$ probability to lose power.
	- $p(S_{t+1} = high | S_t = high, A_t = search) = \alpha$
    - $p(S_{t+1} = low | S_t = high, A_t = search) = 1 − \alpha$

And we can have some experience in this example as in the following picture.
<center>
<img src="https://dibbla.space/bed/joplin/clean_robot_example.png" width=550>
</center>

Notice the low-search in row 3 and row 4. They are the same $(s, a)$. If you consider the first definition of MDP above, you can have $p(-3,high|low,search)=1-\beta$ and $p(r_{search,low}|low,search)=\beta$. Or, you can have $r(low,search)=(1-\beta)(-3)+\beta r_{search}$, which is an expectation of taking search when battery is low.

## Objective in MDPs
We can have different objectives: undiscounted return, discounted return and average return. 

**Discounted Return** is just a discounted summation:

$$G_t=R_{t+1} + \gamma R_{t+2}+\dots=\sum^{T-t-1}\_{k=0}\gamma^k R_{t+k+1}$$

**Average Return** takes the other form:

$$G_t=\frac{1}{T-t-1}(R_{t+1} + R_{t+1}+\dots)=\frac{1}{T-t-1}\sum^{T-t-1}\_{k=0} R_{t+k+1}$$

The discounted reward balances the importance attached to immediate rewards and future rewards. For example, if $\gamma=0$, then we only cares the immediate reward. And $\gamma$ close the 1 leads to far-sighted evaluation. It is mathematically convenient to have discount factor and avoids the infinite reward in cyclic Markov processes.

The agent's goal is to maximize the *(expected)* return $G_t$ by using certain policy. A policy is $\pi:S\times A\rightarrow [0,1]$. It is the probability of taking an action in certain state.

## Value Functions and Optimal Values
- The value function gives the long-term value of state $s$:
	- $v_{\pi}(s)=\mathbb{E}[G_t|S_t=s,\pi]$
- We also defined the state-action value:
	- $q_\pi(s,a)=\mathbb{E}[G_t|S_t=s,A_t=a,\pi]$
- Noted that for any state, $v_{\pi}(s)=\sum_{a}\pi(a|s)q_\pi (s,a)=\mathbb{E}[q_\pi(S_t,A_t)|S_t=s,\pi]$

If we look over all the policies, we can find a maximum value function over them. That is what we called as optimal value function:

$$v^*(s)=max_{\pi}v_\pi(s)$$

Also, we can find a optimal state-action value function:

$$q^*(s,a)=max_{\pi}q_\pi(s,a)$$

Optimal value functions defines the best possible performance in a MDP. And MDP is *solved* if they are found. Based on value functions, we can also defined a **partial ordering** over policies that:
$$\pi\geq\pi' \iff v_\pi(s)\geq v_{\pi'}(s),\forall s$$

And we have a Optimal Policy Theorem:
> **Theorem**: for any Markov decision process
> - There exists an optimal policy $\pi^*$ is better than or equal to all other policies, and can be not unique
> - All optimal policies achieve the optimal value function
> - All optimal policies achieve the optimal state-action function

One easy way to get an optimal function is to act greedily with optimal state-action function, i.e. $q^*$.

## Bellman Equations
Bellman equations describes the recursive nature of the value function and state-value function.

As for value function:
$$
\begin{align}
v_\pi(s) &= \mathbb{E}[R_{t+1}+\gamma G_{t+1}|S_t=s,\pi] \newline
&=\mathbb{E}[R_{t+1}+\gamma v_\pi(S_{t+1})|S_t=s,A_t\sim\pi(S_t)] \newline
&= \sum_{a} \pi(a|s)\sum_{r}\sum_{s'}p(r,s'|s,a)(r+\gamma v_\pi(s'))
\end{align}
$$

The last step just explicitly write down the expectation: for all the possible actions chosen by the policy, calculate the expected $r$ and $v_\pi(s)$ with the joint probability.

As for state-value function, similarly:
$$
\begin{align}
q_\pi(s,a)&=\mathbb{E}[R_{t+1}+\gamma v_\pi(S_{t+1})|S_t=s,A_t=a] \newline
&=\mathbb{E}[R_{t+1}+\gamma q(S_{t+1},A_{t+1})|S_t=s,A_t=a] \newline
&=\sum_r \sum_{s'} p(r,s'|s,a)(r+\gamma \sum_{a'}\pi(a'|s')q_\pi (s',a'))
\end{align}
$$

For the optimal case, we can also write Bellman Optimal Equation:
$$
\begin{align}
v^\*(s)&=max_a[r(s,a)+\gamma \sum_{s'} p(s'|a,s) v^\*(s')] \newline
q^\*(s,a)&=r(s,a)+\gamma\sum_{s'} p(s'|s,a)max_{a'\in A}\ q^*(s',a')
\end{align}
$$

Some intuition of the $q$ is that, after taking the best action now, we can still pick the optimal value ever after.

## Solutions with Bellman Equation
There are 2 kind of problems in RL:
1. Estimating $v_\pi$ or $q_\pi$. This is called policy evaluation or prediction.
	1. Given a policy, what is my expected return under that policy?
	2. What is my expected return if I do ...?
2. Control:
	1. What is the optimal way of behaving? What is the optimal value?
	2. How should I do to maximize the return ...?

In small MDPs, we can have a linear equation solution to solve the value function.

$$\boldsymbol{v}=\boldsymbol{r}^{\pi}+\gamma \boldsymbol{P}^\pi \boldsymbol{v}$$

where
$$
v_i=v(s_i) \newline
r_i^\pi=\mathbb{E}[R_{t+1}|S_t=s_i,A_t\sim \pi(S_t)] \newline
P_{ij}^\pi = p(s_j|s_i)
$$

However, solving the problem has computational complexity $O(|S|^3)$, so we can only use it in small MDPs. For larger problems, we can use other iterative methods including Dynamic Programming, Monte-Carlo evaluation, Temporal-Difference Learning, etc.

## Solving the Bellman Optimal Equation

The Bellman optimality equation is non-linear. So we cannot use the direct solution above. However, many other methods can be applied:

- Use models/Dynamic Programming
	- Value Iteration
	- Policy Iteration
- Using Samples
	- Monte Carlo
	- Q-Learning
	- Sarsa

Here we mainly focus on dynamic programming.

> Dynamic programming refers to a collection of algorithms that can be used to compute optimal policies given a perfect model of environment as a MDP. **Sutton & Barto 2018**

All such methods consists of 2 parts: policy evaluation & policy improvement.

## Policy Evaluation & Improvement
As we have $v_{\pi}(s)=\mathbb{E}[G_t|S_t=s,\pi]$, we now turn it into an update:
$$\forall s:v_{k+1}(s)\leftarrow \mathbb{E}[R_{t+1}+\gamma v_k(S_{t+1})|s,\pi]$$

This always converge if $\gamma$ is less than 1. We update until $v_k=v_{k+1}$. And we can use the evaluation to improve our policy by greedily choose the best evaluated action.

This is what we called as policy iteration.

We also have value iteration from the perspective of Bellman Optimality Equation with the update:

$$\forall s,v_{k+1}(s)\leftarrow max_a \mathbb{E}[R_{t+1}+\gamma v_k(S_{t+1})|S_t=s,A_t=a]$$

This is equivalent to policy iteration, with k = 1 step of policy evaluation between each two (greedy) policy improvement steps
| Problem    | Bellman Equation               | Algorithm                   |
|:----------:|:------------------------------:|:---------------------------:|
| Prediction | Bellman Expectation Equation   | Iterative Policy Evaluation |
| Control    | Bellman Expectation Equation + (Greedy) Policy Improvement| Policy Iteration            |
| Control    | Bellman Optimality Equation    | Value Iteration             |
