---
background: /img/bg-sci-log.jpg
categories: learning
layout: post
permalink: /learning/20261210-quantum-angular-momentum-coupling
subtitle: Experience Sharing
title: "20261210+量子力学的角动量耦合"
math: true
last_modified_at: 2026-12-10
---

# 角动量耦合：从总角动量到单态与三重态

参考 Griffiths《量子力学》第 4.4.3 节，重点理解角动量合成规则、总角动量本征态及两种表象之间的关系。

## 一、什么是角动量耦合？

角动量耦合是将两个独立的角动量合成为总角动量，并研究总角动量的本征值与本征态。

<div class="math-display" markdown="0">
\[
\boxed{\hat{\mathbf J}=\hat{\mathbf J}_1+\hat{\mathbf J}_2}
\]
</div>

总角动量仍满足角动量的基本对易关系：

<div class="math-display" markdown="0">
\[
[J_x,J_y]=i\hbar J_z,\qquad [J^2,J_z]=0.
\]
</div>

**需要记住：** 角动量合成是数学上的描述方式，不意味着两个角动量之间一定存在物理相互作用。

---

## 二、总角动量量子数如何确定？

<div class="math-display" markdown="0">
\[
\boxed{j=\lvert j_1-j_2\rvert,\ \lvert j_1-j_2\rvert+1,\ldots,j_1+j_2}
\]
</div>

<div class="math-display" markdown="0">
\[
\boxed{m=m_1+m_2}
\]
</div>

<div class="math-display" markdown="0">
\[
\boxed{m=-j,-j+1,\ldots,j}
\]
</div>

总角动量的本征值为：

<div class="math-display" markdown="0">
\[
\hat J^2\lvert j,m\rangle=\hbar^2j(j+1)\lvert j,m\rangle
\]
</div>

<div class="math-display" markdown="0">
\[
\hat J_z\lvert j,m\rangle=m\hbar\lvert j,m\rangle
\]
</div>

**需要记住：** 总角量子数不一定等于两个角量子数之和；总磁量子数等于组成该态的非耦合基矢的磁量子数之和。每个给定的 j 对应 2j+1 个磁量子数。

例如，轨道角量子数 l=1、自旋量子数 s=1/2 时，总角量子数 j 可以为 1/2 或 3/2，分别对应 2 个和 4 个态，合成前后总态数均为 6。

---

## 三、什么是单态与三重态？

两个自旋均为 1/2 的粒子合成后，总自旋量子数 S 可以为 0 或 1；总自旋平方的本征值分别为 0 和 2ℏ²。

**三重态（Triplet）：** S=1，三个对称自旋态。

<div class="math-display" markdown="0">
\[
\lvert 1,1\rangle=\lvert \uparrow\uparrow\rangle
\]
</div>

<div class="math-display" markdown="0">
\[
\lvert 1,0\rangle=\frac{\lvert \uparrow\downarrow\rangle+\lvert \downarrow\uparrow\rangle}{\sqrt{2}}
\]
</div>

<div class="math-display" markdown="0">
\[
\lvert 1,-1\rangle=\lvert \downarrow\downarrow\rangle
\]
</div>

**单态（Singlet）：** S=0，一个反对称自旋态。

<div class="math-display" markdown="0">
\[
\lvert 0,0\rangle=\frac{\lvert \uparrow\downarrow\rangle-\lvert \downarrow\uparrow\rangle}{\sqrt{2}}.
\]
</div>

**需要记住：** 两个粒子的自旋均不为零，但总自旋可以为零。单态与三重态的零投影态都具有 m=0，却具有不同的总自旋平方本征值；单独的反平行自旋乘积态不是总自旋平方的本征态。

---

## 四、什么是耦合表象和非耦合表象？

**非耦合表象：** 分别用两个角动量及其投影的量子数描述系统。

<div class="math-display" markdown="0">
\[
\lvert j_1,m_1\rangle\otimes\lvert j_2,m_2\rangle
\]
</div>

**耦合表象：** 用两个角动量的大小、总角动量及其投影的量子数描述系统。

<div class="math-display" markdown="0">
\[
\lvert j_1,j_2;j,m\rangle
\]
</div>

两种表象通过 Clebsch–Gordan 系数（CG 系数）转换：

<div class="math-display" markdown="0">
\[
\lvert j_1,j_2;j,m\rangle=\sum_{m_1,m_2}
\langle j_1m_1,j_2m_2\mid jm\rangle
\lvert j_1,m_1\rangle\lvert j_2,m_2\rangle.
\]
</div>

**需要记住：** 两种表象描述的是同一个量子系统，只是选择的基底不同。CG 系数就是基底变换的展开系数。

---

## 五、角动量耦合与自旋轨道耦合有什么关系？

轨道角动量与自旋角动量可以合成总角动量。中心势中的 SOC 常写成以下形式：

<div class="math-display" markdown="0">
\[
\hat{\mathbf J}=\hat{\mathbf L}+\hat{\mathbf S}
\]
</div>

<div class="math-display" markdown="0">
\[
\hat H_{\mathrm{SOC}}=\lambda\hat{\mathbf L}\cdot\hat{\mathbf S}
\]
</div>

<div class="math-display" markdown="0">
\[
\boxed{\hat{\mathbf L}\cdot\hat{\mathbf S}
=\frac12(\hat J^2-\hat L^2-\hat S^2)}.
\]
</div>

**需要记住：** SOC 是一种物理相互作用，而角动量合成是数学描述。对于上述旋转对称的 SOC 模型，不同 j 的态可以具有不同能量，且总角动量守恒；轨道角动量和自旋角动量的分量一般不再分别守恒，但各自的平方仍然守恒。

实际晶体中，完整哈密顿量可能不具备连续旋转对称性，不能仅凭存在 SOC 就断言总角动量守恒。

---

## 六、常见问题与核心结论

| 问题 | 简明回答 |
| --- | --- |
| 什么是角动量耦合？ | 将两个角动量合成为总角动量，研究其本征值和本征态。 |
| 总角量子数和总磁量子数如何确定？ | j 从两者之差的绝对值到两者之和，步长为 1；m=m₁+m₂。 |
| 两个自旋 1/2 的粒子能形成什么态？ | 总自旋为 0 的单态和总自旋为 1 的三重态。 |
| 单态与三重态有什么区别？ | 总自旋量子数、态数和自旋部分的交换对称性不同。 |
| 两个反平行自旋一定形成单态吗？ | 不一定，反平行自旋乘积态是单态与零投影三重态的叠加。 |
| 什么是耦合表象与非耦合表象？ | 前者描述总角动量，后者分别描述各角动量，两者是同一系统的不同基底。 |
| CG 系数有什么作用？ | 实现耦合表象与非耦合表象之间的基底变换。 |
| 角动量合成是否意味着存在相互作用？ | 不意味着；相互作用由 Hamiltonian 决定。 |
| SOC 与角动量耦合有什么关系？ | SOC 是轨道与自旋之间的相互作用，可利用总角动量本征态分析旋转对称模型中的能级分裂。 |

**核心：** 掌握总角动量的合成规则、单态与三重态、两种表象的关系，以及角动量合成与物理相互作用的区别。
