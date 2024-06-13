---
title: "RL Note 0: Basics"
date: 2022-11-19T15:04:33+08:00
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

It is satisfying to build solid foundation for future research or study. Starting form this note, I'll do a review of basic RL/DRL knowledge. The notes are organized according to, but not sticking to, DMxUCL Reinforcement Learning Lecture Series 2021. The new course is better than David Silver one as the video quality is improved. But David Silver's notes & video still helps a lot. Reference and URLs can be found in following:

> Course [Link](https://www.deepmind.com/learning-resources/reinforcement-learning-lecture-series-2021)
> [Lecture 1 Slide](https://storage.googleapis.com/deepmind-media/UCL%20x%20DeepMind%202021/Lecture%201%20-%20introduction.pdf)


## What is Reinforcement Learning

One possible definition of intelligence is: to be able to learn to make decisions to achieve goals. Starting from this definition, we can define RL by its several features:
1. Learning by interacting with environment
2. Goal-directed, as human and animals do
3. It is an active process and the interaction is sequential
4. We are trying to optimise a reward signal

The interaction between agent and environment can be represented by this classic graph(interaction loop)

<center>

```mermaid
graph LR;
A[Agent]
B[Environment]

A--Action-->B
B--Observation-->A
```

</center>
As can be reflected by 2. and 4., RL is based on a reward hypothesis:
> *Any goal can be formulated as the outcome of maximizing a cumulated reward*

There are 2 major reasons explaining why RL:
1. RL finds solutions
2. RL adapts online(adapt to environment change)

Note that the second point is not (just) about generalization — it is about continuing to learn efficiently online, during operation

To sum up, RL is the science and framework of learning to make decisions from interaction.

## Formulating RL Problem

### Interaction
As shown in this graph:

<center>

```mermaid
graph LR;
A[Agent]
B[Environment]

A--Action-->B
B--Observation-->A
```

</center>

At each time step $t$, **1)** the agent receives an observation $O_t$ and reward $R_t$, and execute action $A_t$ **2)** the environment receives an action $A_t$ and emits the reward $R_t$ and next observation $O_{t+1}$.

### Markov Decision Process
MDP is a great framework for decision problems. 

A decision process is Markov if
$$p(r,s|S_t,A_t) = p(r,s| \mathcal{H}_t, A_t)$$
This does not mean current state contains everything, just adding history does not help. $S_t$ is some sort of compression of $\mathcal{H}$. 

### Reward and Value
A **reward** $R_t$ is a scalar feedback signal. The agent's goal is to maximize cumulative reward $G_t = R_{t+1} + R_{t+2} +\dots$, which is called **return**.

From the current state $s$, the expected future reward is **value**:
$$v(s) = \mathbf{E}[R_{t+1} + R_{t+2} +\dots | S_t =s]$$

Agent uses a **policy** $S \rightarrow A$ selects action to maximize value. We are possible to condition value on actions, which is **Q-value**:
$$q(s,a)=\mathbf{E}[G_t|S_t=s,A=a]$$

If we put the sequence of observations, actions and rewards together, we can have what is called history:

$$\mathcal{H}\_t = O_0,A_0,R_1,O_1 \dots O_{t-1},A_{t-1},R_t,O_t$$

### Inside the Agent
As a RL problem consists of environment, reward, and agent, agent has its own component:
- **Agent states**, internal states of agent
- Policy
- Value Function
- Model
- ...

#### Agent state 
Here it can be quite confusing. According to Hado, agent state can be quite diverse. It can be null state, immediate observation. It can be more complicated state of course. Hado also noted that "(agent) state refers to everything that the agent takes along with it from one time to the next." This idea of agent state can be found in original DQN. Instead of using immediate observation(or state in DQN Atari case), DQN utilizes 4 frames. We use $S_t$ for agent state.

Despite the prior knowledge added to the agent, history $\mathcal{H}$ is the only thing that we can use to  construct agent state. This make sense as history tells things about the past interactions.

Value function and model are more optional than agent state and policy, as we always need a policy and an agent state. 

Since we have partially observable case(POMDP, see next part *Inside the Environment*), using observation as state would not be Markovian(it can be, but it might not). We can design the agent state so that it can be Markovian. Say agent state is a function of the history, assuming $S_t=O_t$, agent state can be updated:
$$S_{t+1}=u(S_t,A_t,R_{t+1},O_{t+1})$$
where $u$ is called state update function. In this case, agent state contains all history.

Here is an example:

<center>
<img src="https://dibbla.space/bed/joplin/same_observation.png" width=300>
</center>

If the agent are in the 2 position shown in the picture, it fails to tell what to do if it only takes observation as agent state. We may use:
- Immediate observation
- Last 2 observation
- Updated by $u$

constructing a Markovian agent state isn't always possible. 

#### Policy
Policy is a mapping from state to action:
- Deterministic $A=\pi(S)$
- Stochastic $\pi(A|S)=p(A|S)$

#### Value Function
We have seen the definition of the value function. It can be conditioned on policy inside an agent:
$$v_{\pi}(s)=\mathbf{E}[R_{t+1},\gamma R_{t+2},\gamma^2 R_{t+1},\dots|S_t=s,\pi]$$
You can see a discounted factor here $\gamma \in [0,1]$. It reflects the trade-off of short-term reward vs long-term reward. Noted that if $\gamma=1$, we care about every result and do not care about the order obtaining them. Value function can be used to determine how good the state is. We can also use it for select action(policy gradient idea).

Return function can be written in recursive form:
$$G_t=R_{t+1}+\gamma G_{t+1}$$
Value function can be recursive as well:
$$v_{\pi}(s)=\mathbf{E}[R_{t+1} + \gamma G_{t+1}|S_t=s,A_t \sim \pi(s)]$$
$$v_{\pi}(s)=\mathbf{E}[R_{t+1} + \gamma v_{\pi}(S_{t+1})|S_t=s,A_t \sim \pi(s)]$$

This is the famous **Bellman Equation**.

A similar equation for optimal value is:
$$v_{\*}(s)=max_a \mathbf{E}[R_{t+1} + \gamma v_{\*}(S_{t+1})|S_t=s,A_t=a]$$
which does not depends on policy.

With a optimal value function, we can behave optimally.

#### Models
Model predicts what happens next, we may predict the next state ($\mathcal{P}$) or the next reward ($\mathcal{R}$).
$$\mathcal{P}(s,a,s')\approx p(S_{t+1}=s'|S_t=s,A_t=a)$$
$$\mathcal{R}(s,a)\approx \mathbb{E}[R_{t+1}|S_t=s,A_t=a]$$

Notice that model does not give us immediate policy, so a planning component is required.

### Inside the Environment
As agents have agent states, the environment has its own internal state called **environment state**. This is what the environment uses to decide next state. Environment states are often invisible to agent and often contain many(irrelevant) information.

If the environment is visible to agent, $S_t = O_t = environment\ state$, it is fully observable case which is rare. If not, it is a partially observable case. Partially observable case in MDP is POMDP.

## Types of RL agents & RL subproblems
### Agent categories
We may divide agents into different categories with different criteria.

Policy and Value:
- Value Based
- Policy Based
- Actor Critic

Model:
- Model Based
	- with optional value/policy
- Model Free

### Subproblems
There are also different types of subproblems in RL:
- Prediction: evaluate the future (for a given policy)
- Control: optimise the future (find the best policy)
- Learning: learn unknown environments
- Planning: behave well in given model


### One more thing
It is sometimes confusing: when does the agent get the reward? In this series of notes, we follow this order: from initial state $s_0$, we take $a$, get the reward $r_1$ and enter $s_1$.