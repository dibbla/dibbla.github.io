---
title: "RL note 3: Theoretical Foundation of DP"
date: 2023-01-17T07:05:07+08:00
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

As in [RL note 2](https://dibbla.space/posts/learn_notes/note_for_rl/bellman_mdp/), we discussed the Dynamic Programming methods for prediction and control in MDP i.e. evaluating how good the given policy is & how to perform optimally in a MDP. In this note, we are going to discuss several theoretical notations for formalizing DP methods and further discuss several properties of them.

Notice that this part of content has some intense math. So I will not show most proofs. They can be found in the [original slide](https://storage.googleapis.com/deepmind-media/UCL%20x%20DeepMind%202021/Lecture%204%20-%20Theoretical%20Fundamentals%20of%20DP%20Algorithms.pdf). 

A super [good slide](https://web.stanford.edu/class/cme241/lecture_slides/BellmanOperators.pdf) for reference from Stanford, from a vector perspective.

## Preliminaries
We are going to talking about several concepts first before we move to the core topic.

### Normed Vector Spaces
Normed Vector Spaces is a vector space $\mathcal{X}$ + a norm $||.||$ on the elements of $\mathcal{X}$.
Norms are defined a mapping $\mathcal{X}\rightarrow \mathbb{R}$ s.t:
1. $||x||\geq 0,\forall x \in \mathcal{X}$ and if $||x||=0$ then $x$ is a zero vector
2. $||\alpha x||=|\alpha| ||x||$ (homogeneity)
3. $||x_1 + x_2||\leq ||x_1|| + ||x_2||$ (triangle inequality)

We now only discuss $\mathcal{X}=\mathbb{R}^d$

### Contraction Mapping
Let $\mathcal{X}$ be a vector space, equipped with a norm $||.||$. A mapping $\mathcal{T}:\mathcal{X}\leftarrow\mathcal{X}$ is a $\alpha$-contraction if for any $x_1,x_2 \in \mathcal{X}$, $\exist \alpha \in [0,1)$ s.t.

$$||\mathcal{T}x_1-\mathcal{T}x_2|| \leq \alpha||x_1-x_2||$$

- If $a\in [0,1]$, then we call $\mathcal{T}$ non-expanding
- Every contraction is also by definition Lipschiz, thus it is also continuous. In particular: If $x_n \rightarrow ||.||x$ then $\mathcal{T}x_n\rightarrow \mathcal{T}x$

### Fixed Point
A point/vector $x\in\mathcal{X}$ is a fixed point of an operator $\mathcal{T}$ if $\mathcal{T}x=x$.

### Banach Fixed Point Theorem
Let X a **complete normed vector space**, equipped with a norm $||.||$ and $\mathcal{T} : \mathcal{X} \rightarrow \mathcal{X}$ a $\gamma$-contraction mapping, then:
1. $\mathcal{T}$ has a unique fixed point
2. $\forall x_0 \in \mathcal{X}$, the sequence $x_{n+1} = \mathcal{T}x_n$ converges to $x^\*$ in a geometric fashion:
$$||x_n-x^\*||\leq \gamma^n ||x_0 - x^\*||$$
Thus $lim_{n\rightarrow\infin}||x_n-x^\*||\leq lim_{n\rightarrow\infin}(\gamma^n||x_0-x^\*||)=0$

### An important inequality
$$|max_a f(a)-max_b g(b)| \leq max_a |f(a)-g(a)|$$

## Bellman Operators
Bellman operators are a kind of operators that can be applied to functions. They are able to transform the function (mapping the function into the original function space) and thus "update" the target function.

### Bellman Optimality Operator
Given an MDP, $M = <S, A, p, r, \gamma>$, let $\mathcal{V} \equiv  \mathcal{V}\_\mathcal{S}$ be the space of bounded real-valued functions over $\mathcal{S}$. We define, point-wise, the Bellman Optimality operator $\mathcal{T}^\*\_{\mathcal{V}}:\mathcal{V}\rightarrow \mathcal{V}$ as:

$$(\mathcal{T}^\*\_{\mathcal{V}}f)(s)=max_a[r(s,a)+\gamma \sum_{s'}p(s'|a,s)f(s')], \forall f\in\mathcal{V}$$

We use $\mathcal{T}^\* = \mathcal{T}^\*_{\mathcal{V}}$ for convenience. 

It has some properties. 

First, it has one unique fixed point $v^\*$.
$$\mathcal{T}^\*v^\*=v^\*$$

Second, it is a $\gamma$-contraction wrt. $||.||_{\infin}$.
$$||\mathcal{T}^\*v^\* - \mathcal{T}^\*u||\_{\infin} \leq \gamma ||v-u||\_{\infin}$$

> [Additional reference](https://dibbla.space/bed/joplin/vector_form.jpg), together with Diana Borsa's proof in original slide, might help understanding

Third, it is monotonic.
$\forall u,v \in \mathcal{V}$ s.t. $u\leq v$, component-wise, then $\mathcal{T}^\* u \leq \mathcal{T}^\*v$

### Value Iteration with Bellman Operator
Now with Bellman Operator, we can look at value iteration from a new perspective.

1. Start with $v_0$
2. Update values: $v_{k+1}=\mathcal{T}^\* v_k$

So as $k \rightarrow \infin$, $v_k \rightarrow ||.||_\infin v^\*$. This is a direct application of the Banach Fixed Point Theorem.

###  Bellman Expectation Operator
Similar to Bellman Optimality Equation, we can have  Bellman Expectation Operator corresponding to  Bellman Expectation Equation.

Given an MDP, $M = <S, A, p, r, \gamma>$, let $\mathcal{V} \equiv  \mathcal{V}\_\mathcal{S}$ be the space of bounded real-valued functions over $\mathcal{S}$. For any policy $\pi:\mathcal{S}\times \mathcal{A}\rightarrow [0,1]$, we define, point-wise, the Bellman Expectation Operator $\mathcal{T}^\pi_\mathcal{V}:\mathcal{V} \rightarrow \mathcal{V}$ as:

$$(\mathcal{T}^\pi_{\mathcal{V}}f)(s)=\sum_a \pi(s,a)[r(s,a)+\gamma\sum_{s'}p(s'|a,s)f(s')],\forall f\in\mathcal{V}$$

Similarly, it has some properties.

First, it has one unique fixed point.

Second, is a $\gamma$-contraction wrt. to $||.||_\infin$
$$||\mathcal{T}^\pi v - \mathcal{T}^\pi u||\leq \gamma ||v-u||\_\infin,\forall u,v \in \mathcal{V}$$

Third, it is monotionic.

### Policy Evaluation with Bellman Operator
Now with Bellman Operator, we can look at policy evaluation from a new perspective.

1. Start with $v_0$
2. Update values: $v_{k+1}=\mathcal{T}^\pi v_k$

So as $k \rightarrow \infin$, $v_k \rightarrow ||.||\_\infin v_\pi$. This is a direct application of the Banach Fixed Point Theorem as well.

### q-Function's Operator
For $q$ function, we can derive very similar optimality & expectation operator. Please refer to the original slide.

## Approximate Dynamic Programming
In the previous DP methods, we have assumed perfect knowledges of the MDP and perfect representation of value functions.

However, we usually don't have underlying MDP(sampling/estimation error) and we are not able to exactly represent the value function(approximation error).

Objective: Under the above conditions, come up with a policy $\pi$ that is (close to) optimal.

If we define a approximate operator $\mathcal{A}\mathcal{T}$, value iteration may not converge to optimal value function in general cases.

However,
- Sample versions of these algorithms converge under mild conditions
- Even for the function approximation case, the theoretical danger of divergence is rarely materialised in practice
- There may many value functions that can induce the optimal policy

### Performance of a Greedy Policy
Consider a MDP. Let $q : \mathcal{S} × \mathcal{A} \rightarrow \mathbb{R}$ be an arbitrary function and let $\pi$ be the greedy policy associated with $q$, then:
$$||q^\*-q^\pi||\_\infin \leq \frac{2\gamma}{1-\gamma}||q^\*-q||\_\infin$$
where $q^\*$ is the optimal value function associate with this MDP

### Approximate Policy Iteration
- Start with $\pi_0$.
- Iterate:
	- Policy Evaluation: $q_i = \mathcal{A}q_{\pi_i}$, $(q_i \approx q_{\pi_i})$
	- Greedy Improvement: $\pi_{i+1}=argmax_a q_i(s,a)$