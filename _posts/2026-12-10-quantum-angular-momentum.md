---
background: auto
categories: learning
layout: post
permalink: /learning/20261210-quantum-angular-momentum
subtitle: Experience Sharing
title: "20261210+量子力学的角动量理论"
math: true
last_modified_at: 2026-12-10
---

# 量子力学的角动量：从对易关系到自旋轨道耦合

角动量理论的核心是利用算符的对易关系，推导角动量的量子化规律，并建立轨道角动量、自旋角动量和总角动量的统一描述。

## 一、对易关系

两个算符的对易子定义为：

<div class="math-display" markdown="0">
\[
\boxed{[\hat A,\hat B]=\hat A\hat B-\hat B\hat A}
\]
</div>

- **对易**：对易子为零，算符作用的先后顺序不影响结果。对于通常讨论的离散谱厄米算符，可以选取共同本征基，对应物理量能够同时具有确定值。
- **不对易**：作用顺序一般会影响结果，不能建立共同的完备本征基，但不排除存在个别共同本征态。

对易并不意味着任意量子态都具有两个确定的物理量，也不意味着两个物理量都守恒。

---

## 二、轨道角动量

轨道角动量（Orbital Angular Momentum）来自粒子的空间运动：

<div class="math-display" markdown="0">
\[
\boxed{\hat{\mathbf L}=\hat{\mathbf r}\times\hat{\mathbf p}}
\]
</div>

由位置与动量的基本对易关系，可以得到：

<div class="math-display" markdown="0">
\[
[\hat L_x,\hat L_y]=i\hbar\hat L_z
\]
</div>

<div class="math-display" markdown="0">
\[
[\hat L_y,\hat L_z]=i\hbar\hat L_x
\]
</div>

<div class="math-display" markdown="0">
\[
[\hat L_z,\hat L_x]=i\hbar\hat L_y
\]
</div>

定义角动量平方，并进一步得到：

<div class="math-display" markdown="0">
\[
\hat L^2=\hat L_x^2+\hat L_y^2+\hat L_z^2,
\qquad
\boxed{[\hat L^2,\hat L_i]=0}
\]
</div>

**物理结论：** 非零角动量的三个分量不能同时具有确定值，但角动量的大小与任意一个选定方向的分量可以同时确定。通常选择 \(L^2\) 和 \(L_z\)。

它们的共同本征值方程为：

<div class="math-display" markdown="0">
\[
\boxed{\hat L^2\lvert l,m\rangle=\hbar^2l(l+1)\lvert l,m\rangle}
\]
</div>

<div class="math-display" markdown="0">
\[
\boxed{\hat L_z\lvert l,m\rangle=m\hbar\lvert l,m\rangle}
\]
</div>

<div class="math-display" markdown="0">
\[
l=0,1,2,\ldots,\qquad m=-l,-l+1,\ldots,l
\]
</div>

- **角量子数 l**：决定轨道角动量的大小，即 \(\hbar\sqrt{l(l+1)}\)。
- **磁量子数 m**：决定轨道角动量在 z 方向上的投影，即 \(m\hbar\)。
- 给定 l，有 \(2l+1\) 个不同的 m 值；这些态不一定能量简并。

在位置表象中，轨道角动量的角向本征函数为球谐函数 \(Y_l^m(\theta,\phi)\)，与原子轨道的角度分布有关。s、p、d、f 轨道分别对应 l = 0、1、2、3。

---

## 三、升降算符

升降算符（Ladder Operators）是为了联系不同的角动量本征态而构造的数学工具：

<div class="math-display" markdown="0">
\[
\boxed{\hat L_\pm=\hat L_x\pm i\hat L_y}
\]
</div>

作用在角动量本征态上：

<div class="math-display" markdown="0">
\[
\hat L_\pm\lvert l,m\rangle
=\hbar\sqrt{l(l+1)-m(m\pm1)}\,\lvert l,m\pm1\rangle
\]
</div>

- 升算符：使磁量子数 m 增加 1。
- 降算符：使磁量子数 m 减少 1。
- **角量子数 l 不变**，即角动量大小不变，改变的是 z 方向的投影。

例如，l = 1 时，三个态之间的关系为：

<div class="math-display" markdown="0">
\[
\lvert 1,-1\rangle\ \underset{L_-}{\overset{L_+}{\rightleftarrows}}\
\lvert 1,0\rangle\ \underset{L_-}{\overset{L_+}{\rightleftarrows}}\
\lvert 1,1\rangle
\]
</div>

由于角动量平方固定，升降过程存在上下限：

<div class="math-display" markdown="0">
\[
\hat L_+\lvert l,l\rangle=0,\qquad
\hat L_-\lvert l,-l\rangle=0.
\]
</div>

**核心用途：** 利用升降算符及其终止条件推导角动量本征值和量子数的取值规则，并构造其他本征态。一般角动量代数允许整数和半整数角量子数；轨道角动量取整数还需要空间波函数的单值性等条件。

升降算符是一种数学操作，并不代表粒子自动发生了物理跃迁。

---

## 四、自旋角动量与泡利矩阵

自旋角动量（Spin Angular Momentum）是粒子的内禀角动量，并不是粒子真的绕自身轴旋转，也不能由位置与动量的叉乘得到。

自旋与轨道角动量具有相同的代数结构：

<div class="math-display" markdown="0">
\[
[\hat S_i,\hat S_j]=i\hbar\varepsilon_{ijk}\hat S_k,
\qquad [\hat S^2,\hat S_i]=0.
\]
</div>

其本征值方程为：

<div class="math-display" markdown="0">
\[
\hat S^2\lvert s,m_s\rangle=\hbar^2s(s+1)\lvert s,m_s\rangle
\]
</div>

<div class="math-display" markdown="0">
\[
\hat S_z\lvert s,m_s\rangle=m_s\hbar\lvert s,m_s\rangle
\]
</div>

对于电子，自旋量子数固定为 1/2：

<div class="math-display" markdown="0">
\[
\boxed{s=\frac12,\qquad m_s=\pm\frac12}
\]
</div>

因此电子自旋沿任意选定方向的测量结果只能是 \(\pm\hbar/2\)。在自旋 z 分量的本征基中，两个基矢分别为自旋向上和自旋向下。

**泡利矩阵（Pauli Matrices）** 是自旋 1/2 算符的矩阵表示所使用的三个基本矩阵：

<div class="math-display" markdown="0">
\[
\sigma_x=\begin{pmatrix}0&1\\1&0\end{pmatrix},\quad
\sigma_y=\begin{pmatrix}0&-i\\i&0\end{pmatrix},\quad
\sigma_z=\begin{pmatrix}1&0\\0&-1\end{pmatrix}.
\]
</div>

<div class="math-display" markdown="0">
\[
\boxed{\hat S_i=\frac{\hbar}{2}\sigma_i}
\]
</div>

泡利矩阵的基本性质为：

<div class="math-display" markdown="0">
\[
\sigma_i\sigma_j=\delta_{ij}I+i\varepsilon_{ijk}\sigma_k
\]
</div>

<div class="math-display" markdown="0">
\[
[\sigma_i,\sigma_j]=2i\varepsilon_{ijk}\sigma_k
\]
</div>

<div class="math-display" markdown="0">
\[
\{\sigma_i,\sigma_j\}=2\delta_{ij}I
\]
</div>

**核心：** 泡利矩阵不是将空间波函数转换为自旋的工具，而是用来描述自旋自由度及其算符作用的数学语言。

---

## 五、轨道角动量与自旋角动量的关系

轨道角动量和自旋角动量作用在不同的自由度上，因此任意轨道分量与任意自旋分量相互对易：

<div class="math-display" markdown="0">
\[
\boxed{[\hat L_i,\hat S_j]=0}
\]
</div>

这意味着可以构造同时具有确定 \(L^2\)、\(L_z\)、\(S^2\)、\(S_z\) 的共同本征态：

<div class="math-display" markdown="0">
\[
\lvert l,m_l\rangle\otimes\lvert s,m_s\rangle.
\]
</div>

但二者内部的不同分量仍不对易。此外，**能够同时确定不等于各自守恒**，守恒需要考察相应算符与哈密顿算符的对易关系。

---

## 六、角动量耦合

轨道角动量与自旋角动量可以合成为总角动量（Total Angular Momentum）：

<div class="math-display" markdown="0">
\[
\boxed{\hat{\mathbf J}=\hat{\mathbf L}+\hat{\mathbf S}}
\]
</div>

由于 L 与 S 相互对易，总角动量也满足统一的角动量代数：

<div class="math-display" markdown="0">
\[
[\hat J_i,\hat J_j]=i\hbar\varepsilon_{ijk}\hat J_k,
\qquad [\hat J^2,\hat J_i]=0.
\]
</div>

<div class="math-display" markdown="0">
\[
\hat J^2\lvert j,m_j\rangle=\hbar^2j(j+1)\lvert j,m_j\rangle
\]
</div>

<div class="math-display" markdown="0">
\[
\hat J_z\lvert j,m_j\rangle=m_j\hbar\lvert j,m_j\rangle
\]
</div>

角动量合成的取值规则为：

<div class="math-display" markdown="0">
\[
\boxed{j=\lvert l-s\rvert,\lvert l-s\rvert+1,\ldots,l+s}
\]
</div>

例如，一个 p 轨道电子具有 l = 1、s = 1/2，因此总角动量量子数为 j = 1/2 或 3/2，分别对应 2 个和 4 个磁量子数，总态数仍为 6。

角动量耦合涉及两组常用的基底：

**非耦合表象：** 分别描述轨道角动量与自旋角动量。

<div class="math-display" markdown="0">
\[
\lvert l,m_l\rangle\otimes\lvert s,m_s\rangle
\]
</div>

**耦合表象：** 描述总角动量及其投影。

<div class="math-display" markdown="0">
\[
\lvert l,s;j,m_j\rangle
\]
</div>

Clebsch–Gordan 系数描述这两组基底之间的展开关系。角动量合成是运动学上的数学关系，本身不意味着一定存在相互作用或能级分裂。

---

## 七、自旋轨道耦合与守恒律

自旋轨道耦合（Spin–Orbit Coupling，SOC）是轨道角动量与自旋角动量之间的相互作用。在旋转对称的简化模型中：

<div class="math-display" markdown="0">
\[
\boxed{\hat H_{\mathrm{SOC}}=\lambda\hat{\mathbf L}\cdot\hat{\mathbf S}}
\]
</div>

由总角动量的定义，得到：

<div class="math-display" markdown="0">
\[
\boxed{\hat{\mathbf L}\cdot\hat{\mathbf S}
=\frac12(\hat J^2-\hat L^2-\hat S^2)}
\]
</div>

当耦合系数 λ 为常数时，对应的 SOC 能量为：

<div class="math-display" markdown="0">
\[
E_{\mathrm{SOC}}=\frac{\lambda\hbar^2}{2}
\big[j(j+1)-l(l+1)-s(s+1)\big].
\]
</div>

不同 j 对应不同的 SOC 能量，因此可能产生能级分裂。这是理解原子精细结构的基础之一。

虽然 L 与 S 相互对易，但在上述 SOC 模型中，通常有：

<div class="math-display" markdown="0">
\[
[\hat H_{\mathrm{SOC}},\hat L_z]\ne0,
\qquad
[\hat H_{\mathrm{SOC}},\hat S_z]\ne0.
\]
</div>

因此 L 和 S 的分量一般不再分别守恒；在该旋转对称模型中，\(L^2\) 和 \(S^2\) 仍然守恒，总角动量 J 也守恒。实际晶体中连续旋转对称性可能被破坏，不能直接断言总角动量守恒。

对于不显含时间的可观测量 A：

<div class="math-display" markdown="0">
\[
\boxed{[\hat H,\hat A]=0\ \Longrightarrow\
\frac{d\langle\hat A\rangle}{dt}=0}
\]
</div>

**物理结论：** 角动量是旋转的生成元，连续旋转对称性对应相应角动量分量的守恒。对易关系决定物理量的相容性，而与哈密顿算符的对易关系决定不显含时间的物理量是否守恒。

---

## 八、常见问题与核心结论

| 问题 | 回答要点 |
| --- | --- |
| 什么是对易？ | 两个算符的作用顺序是否影响结果；对易的可观测量可选取共同本征基。 |
| 为什么角动量是量子化的？ | 角动量代数、范数非负及升降算符的终止条件给出离散本征值。 |
| 为什么角动量三个分量不能同时确定？ | 各分量不对易，非零角动量态不能同时具有三个确定分量。 |
| 为什么可以同时确定 L² 与 Lz？ | 两个算符对易，可以构造共同本征态。 |
| 升降算符改变什么？ | 磁量子数改变 1，角量子数不变。 |
| 轨道角动量与自旋有什么区别？ | 前者来自空间运动，后者是粒子的内禀角动量。 |
| 泡利矩阵是做什么的？ | 表示自旋 1/2 的算符。 |
| 轨道和自旋角动量能否同时确定？ | 可以选取共同本征态，但不代表各自的三个分量都确定。 |
| 什么是角动量耦合？ | 多个角动量合成为总角动量，并满足角动量合成规则。 |
| 什么是 SOC？ | 自旋与轨道自由度之间的相互作用，可能引起能级分裂。 |
| 存在 SOC 时哪些角动量守恒？ | 取决于完整哈密顿量的对称性；旋转对称的 L·S 模型中总角动量守恒。 |

与材料计算的联系：SOC 可改变能带的对称性及允许的杂化，从而打开部分能带交叉处的能隙；也可将自旋方向与晶格联系起来，产生磁晶各向异性。具体结果取决于晶体对称性和电子结构。

---

## 九、总结

- **角动量量子化**：大小和选定方向的投影具有离散本征值。
- **对易关系**：决定哪些角动量物理量可以同时确定。
- **升降算符**：改变磁量子数，不改变角量子数。
- **轨道角动量与自旋**：物理来源不同，但遵循相同的角动量代数。
- **角动量耦合**：将多个角动量合成为总角动量。
- **SOC 与守恒律**：相互作用可改变各角动量分量的守恒性质，守恒最终由完整哈密顿量的对称性决定。

**核心：角动量理论是算符、本征值与对易关系的一次系统应用。它利用统一的角动量代数推导量子化规律，并为自旋轨道耦合、磁性及对称性理论建立基础。**
