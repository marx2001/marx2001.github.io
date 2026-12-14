---
background: /img/bg-sci-log.jpg
categories: learning
layout: post
permalink: /learning/20261214-quantum-dynamics
subtitle: Experience Sharing
title: "20261214+量子动力学"
math: true
last_modified_at: 2026-12-14
---

# 量子动力学：从时间演化到守恒律

## 一、量子动力学研究什么？

前面的形式理论研究如何用态矢量和算符描述量子系统，本征值理论研究物理量可以取哪些值，不确定性原理研究物理量的统计涨落受到什么限制。

**量子动力学研究量子态和可观测量如何随时间演化。** 在此基础上，可以进一步判断哪些物理量不随时间变化，从而引出对称性与守恒律。

这一部分与 Griffiths 教材中的含时薛定谔方程、定态、守恒律、时间平移和海森堡绘景等内容相联系。这里重点讨论基本动力学理论，不展开含时微扰和量子跃迁的详细计算。

---

## 二、含时薛定谔方程与时间演化算符

含时薛定谔方程决定量子态如何随时间演化：

<div class="math-display" markdown="0">
\[
\boxed{i\hbar\frac{d}{dt}\lvert\psi(t)\rangle=\hat H(t)\lvert\psi(t)\rangle}
\]
</div>

哈密顿算符 Ĥ 描述系统的能量，同时也是时间演化的生成元。给定哈密顿量和初始态，就可以确定封闭系统的后续演化。

时间演化算符 Û 将初始态变换为任意时刻的量子态：

<div class="math-display" markdown="0">
\[
\lvert\psi(t)\rangle=\hat U(t,0)\lvert\psi(0)\rangle
\]
</div>

当哈密顿量不显含时间时：

<div class="math-display" markdown="0">
\[
\boxed{\hat U(t,0)=e^{-i\hat Ht/\hbar}}
\]
</div>

对于自伴哈密顿量，时间演化算符是酉算符：

<div class="math-display" markdown="0">
\[
\hat U^\dagger\hat U=\hat I
\]
</div>

**物理意义：** 酉演化保持量子态的内积与归一化，因此封闭系统的总概率保持为 1。若哈密顿量显含时间，一般不能直接使用上述简单指数形式。

---

## 三、定态与非定态的时间演化

对于不显含时间的哈密顿量，能量本征态满足：

<div class="math-display" markdown="0">
\[
\hat H\lvert n\rangle=E_n\lvert n\rangle
\]
</div>

相应的时间演化为：

<div class="math-display" markdown="0">
\[
\boxed{\lvert\psi_n(t)\rangle=e^{-iE_nt/\hbar}\lvert n\rangle}
\]
</div>

虽然态矢量随时间获得一个整体相位，但该相位不会改变测量概率。因此，能量本征态的概率分布和不显含时间的可观测量的期望值均不随时间变化，这就是**定态**。

如果初始态是不同能量本征态的叠加，则在离散谱情形下有：

<div class="math-display" markdown="0">
\[
\lvert\psi(t)\rangle=\sum_n c_ne^{-iE_nt/\hbar}\lvert n\rangle
\]
</div>

不同能量对应不同的相位演化，相对相位可能改变，使部分物理量的期望值随时间变化。不过，在不显含时间的哈密顿量下，各能量本征态的占据概率仍然不变。

**需要理解：定态不等于粒子静止，也不等于波函数完全没有时间依赖。**

---

## 四、薛定谔绘景与海森堡绘景

两种绘景是对同一量子动力学的不同数学描述，给出的物理预测完全相同。

| 内容 | 薛定谔绘景 | 海森堡绘景 |
| --- | --- | --- |
| 态矢量 | 随时间演化 | 固定为初始态 |
| 无显式时间依赖的算符 | 保持不变 | 一般随时间演化 |
| 核心方程 | 含时薛定谔方程 | 海森堡运动方程 |

设 Â_S 是薛定谔绘景中的可观测量算符，则海森堡绘景中的对应算符为：

<div class="math-display" markdown="0">
\[
\boxed{\hat A_H(t)=\hat U^\dagger(t,0)\hat A_S(t)\hat U(t,0)}
\]
</div>

两种绘景下的期望值一致：

<div class="math-display" markdown="0">
\[
\langle\psi_S(t)\rvert\hat A_S(t)\lvert\psi_S(t)\rangle
=\langle\psi(0)\rvert\hat A_H(t)\lvert\psi(0)\rangle
\]
</div>

海森堡运动方程为：

<div class="math-display" markdown="0">
\[
\boxed{\frac{d\hat A_H}{dt}=\frac{1}{i\hbar}[\hat A_H,\hat H_H]+\hat U^\dagger\frac{\partial\hat A_S}{\partial t}\hat U}
\]
</div>

其中 Ĥ_H 是哈密顿算符在海森堡绘景中的表示。

**核心：薛定谔绘景让量子态演化，海森堡绘景将这部分演化转移到算符上。改变的是描述方式，而不是物理系统。**

---

## 五、物理量的时间演化与守恒律

在薛定谔绘景中，物理量期望值的时间演化满足：

<div class="math-display" markdown="0">
\[
\boxed{\frac{d\langle\hat A\rangle}{dt}=\frac{1}{i\hbar}\langle[\hat A,\hat H]\rangle+\left\langle\frac{\partial\hat A}{\partial t}\right\rangle}
\]
</div>

如果算符不显含时间，并且与哈密顿算符对易：

<div class="math-display" markdown="0">
\[
\frac{\partial\hat A}{\partial t}=0,\qquad [\hat A,\hat H]=0
\]
</div>

那么：

<div class="math-display" markdown="0">
\[
\boxed{\frac{d\langle\hat A\rangle}{dt}=0}
\]
</div>

此时 A 是守恒量，其测量概率分布也不随时间演化（在通常的良定义对易条件下）。

**两个需要区分的结论：**

- 两个可观测量的算符对易：可以选择共同本征态，使对应物理量同时具有确定值（通常的共同谱分解条件下）。
- 不显含时间的可观测量算符与哈密顿算符对易：对应物理量守恒。

守恒不意味着物理量在任意量子态下具有确定值。比如，当哈密顿量不显含时间时，能量守恒，但不同能量本征态的叠加态仍可以具有非零的能量标准差。

---

## 六、Ehrenfest 定理：量子力学与经典力学的联系

对于质量为 m、处于势场 V(x) 中的一维粒子：

<div class="math-display" markdown="0">
\[
\hat H=\frac{\hat p^2}{2m}+V(\hat x)
\]
</div>

利用期望值演化公式和正则对易关系，可以得到：

<div class="math-display" markdown="0">
\[
\boxed{\frac{d\langle\hat x\rangle}{dt}=\frac{\langle\hat p\rangle}{m}}
\]
</div>

<div class="math-display" markdown="0">
\[
\boxed{\frac{d\langle\hat p\rangle}{dt}=-\left\langle V'(\hat x)\right\rangle}
\]
</div>

这就是 Ehrenfest 定理在位置和动量上的具体形式，表明量子力学的期望值演化具有类似经典运动方程的结构。

**需要注意：** 力的期望值一般不等于在平均位置处计算的力。因此，量子力学的期望值并不总是严格遵循经典粒子的运动轨迹。对于至多二次的势，相关等式成立；对于足够局域且势场平滑的波包，也可以在一定条件下近似成立。

---

## 七、常见问题与核心结论

**1. 量子动力学研究什么？**

研究量子态和可观测量随时间演化的规律，以及哪些物理量守恒。

**2. 含时薛定谔方程和定态薛定谔方程有什么区别？**

含时方程描述量子态的时间演化；定态方程是求解不显含时间的哈密顿算符的能量本征值与本征态的问题。

**3. 时间演化算符有什么作用？为什么是酉算符？**

它将初始态演化到后续时刻。自伴哈密顿量产生酉演化，保持态矢量的内积和总概率。

**4. 什么是定态？定态是否意味着粒子不运动？**

能量本征态在时间演化中只获得整体相位，测量概率及无显式时间依赖的物理量的期望值不变。定态并不意味着粒子静止。

**5. 薛定谔绘景与海森堡绘景有什么区别？**

前者将动力学演化归于态矢量，后者将其转移到算符上；两者的物理预测完全相同。

**6. 什么条件下一个物理量守恒？**

若可观测量算符不显含时间且与哈密顿算符对易，则该物理量守恒。

**7. 两个算符对易与物理量守恒有何区别？**

普通可观测量之间的对易关系涉及测量相容性；与哈密顿量的对易关系结合无显式时间依赖的条件，决定物理量是否守恒。

**8. 能量守恒是否意味着系统一定处于能量本征态？**

不是。不显含时间的哈密顿量保证能量守恒，但系统仍然可以处于不同能量本征态的叠加态。

**9. Ehrenfest 定理说明什么？**

量子力学中位置与动量期望值的运动方程具有经典力学的形式，但一般不意味着量子粒子沿经典轨迹运动。

**10. 量子动力学为什么与对称性有关？**

动力学方程表明，与哈密顿算符对易且不显含时间的可观测量守恒。连续对称性的生成元满足相应条件时，就得到对应的守恒量，例如连续空间平移对应动量守恒，旋转对称性对应相应角动量守恒。

---

## 八、总结

最需要记住的三个公式：

<div class="math-display" markdown="0">
\[
\boxed{i\hbar\frac{d}{dt}\lvert\psi(t)\rangle=\hat H(t)\lvert\psi(t)\rangle}
\]
</div>

<div class="math-display" markdown="0">
\[
\boxed{\hat U(t,0)=e^{-i\hat Ht/\hbar}\quad(\hat H\text{ 不显含时间})}
\]
</div>

<div class="math-display" markdown="0">
\[
\boxed{\frac{d\langle\hat A\rangle}{dt}=\frac{1}{i\hbar}\langle[\hat A,\hat H]\rangle+\left\langle\frac{\partial\hat A}{\partial t}\right\rangle}
\]
</div>

- 哈密顿算符决定封闭量子系统的时间演化。
- 时间演化是酉演化，保持总概率。
- 定态的整体相位不影响测量概率。
- 不同动力学绘景描述同一个物理系统。
- 不显含时间且与哈密顿算符对易的可观测量守恒。

**核心：从薛定谔方程出发，通过时间演化算符和对易关系，研究量子态如何变化、物理量如何变化，以及哪些物理量保持不变。**
