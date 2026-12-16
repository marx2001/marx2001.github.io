---
background: /img/bg-sci-log.jpg
categories: learning
layout: post
permalink: /learning/20261215-quantum-symmetry-conservation
subtitle: Quantum Mechanics
title: "20261215+量子力学：对称性与守恒律"
math: true
last_modified_at: 2026-12-16
---
# 对称性与守恒律：从对称变换到守恒量

本节按照课程板书的顺序，先建立守恒量与对称变换的关系，再讨论宇称、粒子交换、空间平移、时间平移和空间旋转。

## 一、对称变换与守恒量

**1. 守恒量（Conserved Quantity）**

根据 Ehrenfest 定理，物理量期望值的时间演化满足：

<div class="math-display" markdown="0">
\[
\frac{d\langle\hat A\rangle}{dt}
=\left\langle\frac{\partial\hat A}{\partial t}\right\rangle
+\frac{1}{i\hbar}\langle[\hat A,\hat H]\rangle
\]
</div>

如果算符不显含时间，并且与哈密顿算符对易，则对应物理量守恒：

<div class="math-display" markdown="0">
\[
\boxed{\frac{\partial\hat A}{\partial t}=0,\quad
[\hat A,\hat H]=0
\quad\Longrightarrow\quad
\frac{d\langle\hat A\rangle}{dt}=0}
\]
</div>

**2. 幺正变换（Unitary Transformation）**

本节讨论的对称变换由线性幺正算符 Û 描述：

<div class="math-display" markdown="0">
\[
\lvert\psi'\rangle=\hat U\lvert\psi\rangle,
\qquad \hat U^\dagger\hat U=\hat U\hat U^\dagger=I
\]
</div>

幺正的含义是变换保持态矢量的模长和内积不变，并且可逆。厄米算符则满足自身等于其厄米共轭，对应可观测量。两者不是同一个概念。

**3. 算符的变换与对称性条件**

按照板书约定，同时变换量子态和可观测量，期望值保持不变：

<div class="math-display" markdown="0">
\[
\boxed{\hat A'=\hat U\hat A\hat U^\dagger}
\]
</div>

<div class="math-display" markdown="0">
\[
\langle\psi'\lvert\hat A'\rvert\psi'\rangle
=\langle\psi\lvert\hat A\rvert\psi\rangle
\]
</div>

如果变换后哈密顿量本身也保持不变，那么该变换是系统的对称变换：

<div class="math-display" markdown="0">
\[
\boxed{\hat U\hat H\hat U^\dagger=\hat H
\quad\Longleftrightarrow\quad [\hat U,\hat H]=0}
\]
</div>

**核心区别：** 幺正变换保持内积，但并非所有幺正变换都是某个系统的对称变换；后者还要求哈密顿量保持不变。

---

## 二、两类幺正变换：离散变换与连续变换

### 1. 宇称变换（Parity）

宇称变换是空间反演，将所有空间坐标变为相反数。宇称算符 Π̂ 的作用为：

<div class="math-display" markdown="0">
\[
\hat\Pi\lvert\mathbf r\rangle=\lvert-\mathbf r\rangle
\]
</div>

空间反演使位置和动量算符改变符号：

<div class="math-display" markdown="0">
\[
\hat\Pi\hat{\mathbf r}\hat\Pi^\dagger=-\hat{\mathbf r},
\qquad
\hat\Pi\hat{\mathbf p}\hat\Pi^\dagger=-\hat{\mathbf p}
\]
</div>

因此，位置、动量与宇称算符分别反对易。反对易子的定义为 AB + BA，与普通对易子 AB − BA 不同。

宇称变换进行两次就恢复原状，因此宇称算符同时具有幺正性、厄米性和对合性：

<div class="math-display" markdown="0">
\[
\boxed{\hat\Pi^\dagger=\hat\Pi^{-1}=\hat\Pi,
\qquad \hat\Pi^2=I}
\]
</div>

其本征值只能为 +1 或 −1，分别对应偶宇称和奇宇称。如果宇称算符与哈密顿算符对易，则宇称守恒。

<div class="math-display" markdown="0">
\[
\boxed{[\hat\Pi,\hat H]=0\quad\Longrightarrow\quad\text{宇称守恒}}
\]
</div>

### 2. 粒子交换（Transposition / Exchange）

交换算符 T̂ᵢⱼ 用来交换两个粒子的状态。以双粒子体系为例，q₁、q₂ 表示包含空间、自旋等自由度的完整单粒子变量：

<div class="math-display" markdown="0">
\[
\hat T_{12}\psi(q_1,q_2)=\psi(q_2,q_1)
\]
</div>

交换两次恢复原状，与宇称算符具有相同的三种性质：

<div class="math-display" markdown="0">
\[
\boxed{\hat T_{ij}^\dagger=\hat T_{ij}^{-1}=\hat T_{ij},
\qquad \hat T_{ij}^{\,2}=I}
\]
</div>

交换算符的本征值为 +1 或 −1。在通常的玻色子和费米子统计中：

- **玻色子：** 全同粒子的总波函数交换后不变，对应对称态。
- **费米子：** 全同粒子的总波函数交换后变号，对应反对称态。

如果交换算符与哈密顿算符对易，交换对称性在时间演化中保持不变。

**注意：** 宇称变换反演空间坐标，粒子交换则交换粒子标签，两者的物理意义不同。

### 3. 连续幺正变换（Continuous Unitary Transformation）

与宇称、粒子交换不同，连续变换可以通过无穷小参数描述。例如旋转角度或平移距离可以连续变化。

沿用板书中的正号约定，无穷小变换为：

<div class="math-display" markdown="0">
\[
\hat U(\epsilon)=I+i\epsilon\hat F+O(\epsilon^2)
\]
</div>

F̂ 称为生成元（Generator），决定变换在无穷小参数下如何进行。由幺正性可知 F̂ 是厄米算符。将有限参数 a 分成 N 个微小变换并取极限，得到：

<div class="math-display" markdown="0">
\[
\boxed{\hat U(a)=e^{ia\hat F},\qquad \hat F^\dagger=\hat F}
\]
</div>

如果任意参数 a 对应的变换都是系统的对称变换，则生成元与哈密顿算符对易：

<div class="math-display" markdown="0">
\[
\boxed{[\hat F,\hat H]=0}
\]
</div>

当生成元不显含时间时，对应物理量守恒。

- **李群（Lie Group）：** 具有连续参数的群，例如旋转群。
- **李代数（Lie Algebra）：** 描述无穷小变换生成元及其对易关系的数学结构。

目前只需理解生成元与连续变换、守恒律之间的联系。

---

## 三、空间平移变换（Space Translation）

空间平移算符将位置本征态平移距离 a：

<div class="math-display" markdown="0">
\[
\hat T(a)\lvert x\rangle=\lvert x+a\rangle
\]
</div>

平移是幺正变换，反向平移就是原变换的逆。对平移后的量子态，在位置表象中有：

<div class="math-display" markdown="0">
\[
\hat T^\dagger(a)=\hat T(-a),\qquad \psi'(x)=\psi(x-a)
\]
</div>

板书通过位置算符与平移算符的对易关系，说明平移使位置期望值增加 a：

<div class="math-display" markdown="0">
\[
[\hat x,\hat T(a)]=a\hat T(a),\qquad
\hat T^\dagger(a)\hat x\hat T(a)=\hat x+aI
\]
</div>

进一步考虑无穷小平移，可以得到有限平移算符：

<div class="math-display" markdown="0">
\[
\boxed{\hat T(a)=e^{-ia\hat p/\hbar}}
\]
</div>

按照前面的生成元正号约定，此处 F̂ = −p̂/ℏ。

**核心结论：动量是空间平移的生成元。如果哈密顿量在任意距离的连续空间平移下保持不变，则对应方向的动量守恒。**

---

## 四、时间平移变换（Time Translation）

板书将时间平移定义为从 t 到 t − τ。对于不显含时间的哈密顿算符：

<div class="math-display" markdown="0">
\[
\hat U(\tau)\lvert\psi(t)\rangle
=\lvert\psi(t-\tau)\rangle
\]
</div>

<div class="math-display" markdown="0">
\[
\boxed{\hat U(\tau)=e^{i\tau\hat H/\hbar}}
\]
</div>

指数中的正号来自板书采用的向后时间平移约定，与向前时间演化算符的负号并不矛盾。

哈密顿算符与自身对易。如果它不显含时间，则能量守恒。

**核心结论：哈密顿量是时间平移的生成元，时间平移对称性对应能量守恒。**

---

## 五、空间旋转变换（Space Rotation）

绕单位矢量 n 旋转角度 θ，空间坐标的旋转算符为：

<div class="math-display" markdown="0">
\[
\boxed{\hat U(\mathbf n,\theta)
=\exp\left(-\frac{i\theta}{\hbar}\mathbf n\cdot\hat{\mathbf L}\right)}
\]
</div>

板书将无穷小旋转理解为位置的微小位移：

<div class="math-display" markdown="0">
\[
\delta\mathbf r=\epsilon(\mathbf n\times\mathbf r)
\]
</div>

由平移算符及轨道角动量的定义，可以得到旋转的生成元为沿旋转轴的轨道角动量分量。如果同时旋转空间和自旋自由度，则使用总角动量 J = L + S。

**核心结论：角动量是旋转的生成元。如果系统具有绕某一轴的连续旋转对称性，则该轴对应的角动量分量守恒。**

---

## 六、总结

| 连续对称性 | 生成元            | 对应守恒量     |
| ---------- | ----------------- | -------------- |
| 空间平移   | 动量 p̂          | 动量           |
| 时间平移   | 哈密顿算符 Ĥ    | 能量           |
| 空间旋转   | 角动量 L̂ 或 Ĵ | 相应角动量分量 |

对称性描述系统在某种变换下保持不变的性质；守恒律描述物理量在时间演化中保持不变的性质。

**本节最重要的逻辑：连续对称变换使哈密顿量保持不变，其生成元与哈密顿量对易，因此不显含时间的生成元对应守恒量。**
