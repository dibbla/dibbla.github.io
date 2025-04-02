---
title: "DL Basics"
date: 2022-07-15T11:59:43+08:00
draft: False
categories:
- Cheating Sheet
---

{{%collapse summary="Epoch" %}}
An epoch means put the **whole** training set into network for training once. 
.{{% /collapse%}}

{{%collapse summary="Batch" %}}
A whole dataset might be too large for us to compute. So we divide it into several **batch**es, and put batches into the network. This also indicates that we may update the network for multiple times in a single epoch.
.{{% /collapse%}}

{{%collapse summary="Iteration" %}}
Interation number indicates how many times we need to put a dataset into the network. $DatasetSize=Iter*BatchSize$
.{{% /collapse%}}

{{%collapse summary="Quick Stat 1" %}}
Go [here](https://dibbla.space/posts/learn_notes/note_for_ml/mini_stat_review/) 
.{{% /collapse%}}