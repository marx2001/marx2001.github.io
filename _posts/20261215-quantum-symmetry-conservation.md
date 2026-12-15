---
background: /img/bg-sci-log.jpg
categories: learning
layout: post
permalink: /learning/20261215-quantum-symmetry-conservation
subtitle: Quantum Mechanics
title: "20261215+量子力学：对称性与守恒律"
math: true
last_modified_at: 2026-12-15
---

# 对称性与守恒律：从对称变换到守恒量

## 一、核心思想

**对称性**是指对系统进行某种变换后，系统的物理规律或哈密顿量保持不变。对称性与守恒律之间存在直接联系：如果系统具有某种连续对称性，其对应的生成元通常是一个守恒量。

本节主要理解三个问题：

1. 什么是量子力学中的对称变换？
2. 对称变换为什么要求哈密顿量保持不变？
3. 对称性如何对应到物理量守恒？

---

## 二、守恒量与对易关系

### 1. Ehrenfest 定理

物理量算符 \(\hat A\) 的期望值满足：

<div class="math-display" markdown="0">
\[
\boxed{
\frac{d\langle\hat A\rangle}{dt}
=
\left\langle\frac{\partial\hat A}{\partial t}\right\rangle
+\frac{1}{i\hbar}\langle[\hat A,\hat H]\rangle
}
\]
</div>

其中：

- \(\hat A\)：可观测量对应的算符；
- \(\hat H\)：哈密顿算符；
- \([\hat A,\hat H]=\hat A\hat H-\hat H\hat A\)：对易子。

### 2. 守恒量的条件

如果算符不显含时间：

<div class="math-display" markdown="0">
\[
\frac{\partial\hat A}{\partial t}=0
\]
</div>

并且与哈密顿算符对易：

<div class="math-display" markdown="0">
\[
\boxed{[\hat A,\hat H]=0}
\]
</div>

则：

<div class="math-display" markdown="0">
\[
\boxed{\frac{d\langle\hat A\rangle}{dt}=0}
\]
</div>

这表示物理量 \(\hat A\) 的期望值不随时间变化，称为守恒量或运动常量。

**需要区分：** 守恒的是相应物理量的时间演化性质，并不意味着系统中所有物理量都不随时间变化。

---

## 三、量子态的对称变换

### 1. 对称变换算符

量子态经过变换后：

<div class="math-display" markdown="0">
\[
\boxed{|\psi'\rangle=\hat U|\psi\rangle}
\]
</div>

其中 \(\hat U\) 是变换算符。这里讨论的对称变换算符具有两个基本性质：

**线性（Linearity）：**

<div class="math-display" markdown="0">
\[
\hat U(a|\psi\rangle+b|\phi\rangle)
=a\hat U|\psi\rangle+b\hat U|\phi\rangle
\]
</div>

线性变换保持量子态的线性叠加结构。

**幺正性（Unitarity）：**

<div class="math-display" markdown="0">
\[
\boxed{\hat U^\dagger\hat U=\hat U\hat U^\dagger=\hat I}
\]
</div>

因此：

<div class="math-display" markdown="0">
\[
\hat U^\dagger=\hat U^{-1}
\]
</div>

幺正变换保持内积：

<div class="math-display" markdown="0">
\[
\begin{aligned}
\langle\phi'|\psi'\rangle
&=\langle\phi|\hat U^\dagger\hat U|\psi\rangle\\
&=\langle\phi|\psi\rangle
\end{aligned}
\]
</div>

因此，态的归一化和态之间的跃迁概率保持不变。

### 2. 可观测量算符的变换

在与板书相同的变换约定下：

<div class="math-display" markdown="0">
\[
\boxed{\hat A'=\hat U\hat A\hat U^\dagger}
\]
</div>

同时变换量子态及对应的可观测量时，物理预测保持一致：

<div class="math-display" markdown="0">
\[
\boxed{
\langle\psi'|\hat A'|\psi'\rangle
=
\langle\psi|\hat A|\psi\rangle
}
\]
</div>

这里的“期望值不变”指态和对应算符按照同一变换规则一起变换；不能据此认为只变换态、固定算符时，期望值也必然不变。

### 3. 哈密顿量的对称性条件

如果变换是系统的对称变换，则哈密顿量在变换下保持不变：

<div class="math-display" markdown="0">
\[
\hat H'=\hat H
\]
</div>

根据算符变换关系：

<div class="math-display" markdown="0">
\[
\hat U\hat H\hat U^\dagger=\hat H
\]
</div>

利用幺正性，可以得到：

<div class="math-display" markdown="0">
\[
\boxed{[\hat U,\hat H]=0}
\]
</div>

**物理意义：** 对称变换不会改变系统的哈密顿量，因此对称变换算符与哈密顿算符对易。

---

## 四、连续对称性与守恒量

### 1. 连续对称变换的生成元

连续对称变换可以用一个连续参数 \(\epsilon\) 表示，其变换算符常写为：

<div class="math-display" markdown="0">
\[
\boxed{
\hat U(\epsilon)=
\exp\left(-\frac{i\epsilon\hat G}{\hbar}\right)
}
\]
</div>

其中 \(\hat G\) 称为该连续变换的**生成元（Generator）**。

当 \(\epsilon\) 很小时：

<div class="math-display" markdown="0">
\[
\hat U(\epsilon)
\approx
\hat I-\frac{i\epsilon\hat G}{\hbar}
\]
</div>

### 2. 生成元与守恒量

如果系统在该连续变换下具有对称性，则：

<div class="math-display" markdown="0">
\[
\hat U(\epsilon)\hat H\hat U^\dagger(\epsilon)=\hat H
\]
</div>

对无穷小参数展开，可得：

<div class="math-display" markdown="0">
\[
\boxed{[\hat G,\hat H]=0}
\]
</div>

如果 \(\hat G\) 不显含时间，根据 Ehrenfest 定理：

<div class="math-display" markdown="0">
\[
\boxed{\frac{d\langle\hat G\rangle}{dt}=0}
\]
</div>

因此，连续对称性的生成元对应一个守恒量。

### 3. 常见的连续对称性

| 对称性 | 生成元 | 对应的守恒量 |
|---|---|---|
| 空间平移对称性 | 动量算符 \(\hat{\mathbf p}\) | 动量守恒 |
| 空间旋转对称性 | 角动量算符 \(\hat{\mathbf L}\)（含自旋时考虑总角动量） | 角动量守恒 |
| 时间平移对称性 | 哈密顿算符 \(\hat H\) | 能量守恒 |

以上是连续对称性与守恒量之间的典型对应关系。具体系统是否具有相应守恒量，还需要检查其哈密顿量是否具有对应对称性。

---

## 五、离散对称性之一：宇称变换

### 1. 宇称变换的含义

宇称变换（Parity Transformation）也称空间反演，将空间坐标变为相反方向：

<div class="math-display" markdown="0">
\[
\boxed{\mathbf r\longrightarrow-\mathbf r}
\]
</div>

宇称算符记为 \(\hat\Pi\)，其作用为：

<div class="math-display" markdown="0">
\[
\boxed{\hat\Pi|\mathbf r\rangle=|-\mathbf r\rangle}
\]
</div>

### 2. 位置和动量的变换

位置算符在宇称变换下：

<div class="math-display" markdown="0">
\[
\boxed{
\hat\Pi\hat{\mathbf x}\hat\Pi^\dagger
=-\hat{\mathbf x}
}
\]
</div>

动量算符在宇称变换下：

<div class="math-display" markdown="0">
\[
\boxed{
\hat\Pi\hat{\mathbf p}\hat\Pi^\dagger
=-\hat{\mathbf p}
}
\]
</div>

因此，位置和动量算符都与宇称算符反对易：

<div class="math-display" markdown="0">
\[
\{\hat\Pi,\hat{\mathbf x}\}=0,\qquad
\{\hat\Pi,\hat{\mathbf p}\}=0
\]
</div>

其中反对易子定义为：

<div class="math-display" markdown="0">
\[
\{A,B\}=AB+BA
\]
</div>

### 3. 宇称算符的性质

空间反演两次恢复原状，因此：

<div class="math-display" markdown="0">
\[
\boxed{\hat\Pi^2=\hat I}
\]
</div>

宇称算符同时满足：

<div class="math-display" markdown="0">
\[
\boxed{
\hat\Pi^\dagger=\hat\Pi
=\hat\Pi^{-1}
}
\]
</div>

所以它既是幺正算符，也是厄米算符，并且是对合算符（Involutory Operator）。

### 4. 宇称守恒的条件

如果：

<div class="math-display" markdown="0">
\[
\boxed{[\hat\Pi,\hat H]=0}
\]
</div>

则宇称守恒。

对于一维粒子：

<div class="math-display" markdown="0">
\[
\hat H=\frac{\hat p^2}{2m}+V(\hat x)
\]
</div>

如果势能满足：

<div class="math-display" markdown="0">
\[
\boxed{V(-x)=V(x)}
\]
</div>

则哈密顿量具有空间反演对称性，宇称守恒。

### 5. 宇称本征值

由 \(\hat\Pi^2=\hat I\)，宇称本征值只能为：

<div class="math-display" markdown="0">
\[
\boxed{\pi=\pm1}
\]
</div>

- 偶宇称（Even Parity）：\(\psi(-x)=\psi(x)\)。
- 奇宇称（Odd Parity）：\(\psi(-x)=-\psi(x)\)。

**需要理解：** 宇称守恒意味着空间反演对称性保持不变，不意味着位置或动量分别守恒。

---

## 六、离散对称性之二：粒子交换

### 1. 粒子交换算符

粒子交换变换（Transposition / Exchange）是交换两个粒子的状态。交换算符记为 \(\hat T_{ij}\)。

例如：

<div class="math-display" markdown="0">
\[
\boxed{
\hat T_{ij}
|\cdots u_i\cdots u_j\cdots\rangle
=
|\cdots u_j\cdots u_i\cdots\rangle
}
\]
</div>

对于两个粒子的坐标波函数：

<div class="math-display" markdown="0">
\[
\boxed{
\hat T_{12}\psi(\mathbf r_1,\mathbf r_2)
=
\psi(\mathbf r_2,\mathbf r_1)
}
\]
</div>

### 2. 交换算符的性质

交换两次后恢复原来的状态：

<div class="math-display" markdown="0">
\[
\boxed{\hat T_{ij}^{\,2}=\hat I}
\]
</div>

交换算符还满足：

<div class="math-display" markdown="0">
\[
\boxed{
\hat T_{ij}^\dagger
=\hat T_{ij}
=\hat T_{ij}^{-1}
}
\]
</div>

因此，交换算符也是幺正、厄米和对合算符。

### 3. 交换算符的本征值

设：

<div class="math-display" markdown="0">
\[
\hat T_{ij}|\psi\rangle
=\lambda|\psi\rangle
\]
</div>

利用 \(\hat T_{ij}^{\,2}=\hat I\)：

<div class="math-display" markdown="0">
\[
\lambda^2=1
\quad\Longrightarrow\quad
\boxed{\lambda=\pm1}
\]
</div>

因此，交换本征态分为两类：

**对称态：**

<div class="math-display" markdown="0">
\[
\boxed{
\psi(\mathbf r_1,\mathbf r_2)
=
\psi(\mathbf r_2,\mathbf r_1)
}
\]
</div>

交换两个粒子后，波函数不变，对应本征值 \(+1\)。

**反对称态：**

<div class="math-display" markdown="0">
\[
\boxed{
\psi(\mathbf r_1,\mathbf r_2)
=
-\psi(\mathbf r_2,\mathbf r_1)
}
\]
</div>

交换两个粒子后，波函数改变符号，对应本征值 \(-1\)。

### 4. 与玻色子和费米子的联系

对于全同粒子，物理态必须满足相应的交换对称性：

- **玻色子（Bosons）：** 多粒子总波函数关于粒子交换对称。
- **费米子（Fermions）：** 多粒子总波函数关于粒子交换反对称。

这里的总波函数包括空间和自旋等自由度，不能只根据空间波函数判断粒子属于哪一类。

费米子的反对称性还与泡利不相容原理直接相关：两个相同费米子不能占据完全相同的单粒子量子态。

---

## 七、几种对称变换的比较

| 比较 | 宇称变换 | 粒子交换 | 连续对称变换 |
|---|---|---|---|
| 变换对象 | 空间坐标 | 粒子标签或状态 | 随连续参数变化的系统状态 |
| 典型算符 | \(\hat\Pi\) | \(\hat T_{ij}\) | \(\hat U(\epsilon)\) |
| 变换特点 | \(\mathbf r\to-\mathbf r\) | 交换两个粒子的状态 | 可由无穷小变换连续生成 |
| 典型性质 | \(\hat\Pi^2=I\) | \(\hat T_{ij}^2=I\) | \(\hat U(\epsilon)=e^{-i\epsilon\hat G/\hbar}\) |
| 主要物理联系 | 宇称守恒 | 玻色子与费米子的交换对称性 | 生成元对应守恒量 |

---

## 八、需要掌握的问题与简答

### 1. 什么是量子力学中的对称变换？

对称变换是指对量子态进行某种变换后，系统的物理规律保持不变。通常用线性幺正算符 \(\hat U\) 描述：

<div class="math-display" markdown="0">
\[
|\psi'\rangle=\hat U|\psi\rangle
\]
</div>

### 2. 为什么对称变换算符必须是幺正的？

幺正变换保持量子态之间的内积，因此保持归一化和跃迁概率不变，保证变换前后的概率解释一致。

### 3. 如何判断一个变换是不是系统的对称变换？

检查哈密顿量在该变换下是否保持不变：

<div class="math-display" markdown="0">
\[
\hat U\hat H\hat U^\dagger=\hat H
\]
</div>

等价地：

<div class="math-display" markdown="0">
\[
[\hat U,\hat H]=0
\]
</div>

### 4. 对称性与守恒律有什么关系？

连续对称性对应一个生成元 \(\hat G\)。如果哈密顿量在该变换下不变，则：

<div class="math-display" markdown="0">
\[
[\hat G,\hat H]=0
\]
</div>

当 \(\hat G\) 不显含时间时，其期望值守恒。这是量子力学中对称性与守恒律之间的基本联系。

### 5. 什么是宇称变换？

宇称变换是空间反演：

<div class="math-display" markdown="0">
\[
\mathbf r\longrightarrow-\mathbf r
\]
</div>

位置和动量算符在宇称变换下均改变符号。

### 6. 宇称守恒需要满足什么条件？

宇称算符与哈密顿算符对易：

<div class="math-display" markdown="0">
\[
[\hat\Pi,\hat H]=0
\]
</div>

对于一维粒子，若势能满足 \(V(-x)=V(x)\)，则哈密顿量具有宇称对称性。

### 7. 宇称算符为什么只有两个本征值？

因为空间反演两次恢复原状：

<div class="math-display" markdown="0">
\[
\hat\Pi^2=\hat I
\]
</div>

因此本征值满足 \(\pi^2=1\)，只能为 \(+1\) 或 \(-1\)，分别对应偶宇称和奇宇称。

### 8. 什么是粒子交换算符？

粒子交换算符 \(\hat T_{ij}\) 交换两个粒子的状态。对两个粒子而言：

<div class="math-display" markdown="0">
\[
\hat T_{12}\psi(\mathbf r_1,\mathbf r_2)
=\psi(\mathbf r_2,\mathbf r_1)
\]
</div>

### 9. 为什么交换算符的本征值是 \(+1\) 和 \(-1\)？

因为交换两次恢复原状：

<div class="math-display" markdown="0">
\[
\hat T_{12}^{\,2}=\hat I
\]
</div>

所以其本征值满足 \(\lambda^2=1\)，只能为 \(+1\) 或 \(-1\)。

### 10. 玻色子和费米子的波函数有什么区别？

玻色子的多粒子总波函数在交换两个全同粒子后保持不变；费米子的多粒子总波函数在交换后改变符号。

### 11. 宇称变换和粒子交换有什么区别？

宇称变换是将空间坐标反演，即 \(\mathbf r\to-\mathbf r\)；粒子交换是交换两个粒子的标签或状态。两者都是离散变换，但物理含义不同。

### 12. 守恒量与对称变换算符对易有什么区别？

对于不显含时间的可观测量 \(\hat A\)，若 \([\hat A,\hat H]=0\)，则 \(\hat A\) 是守恒量。若对称变换算符 \(\hat U\) 满足 \([\hat U,\hat H]=0\)，则系统具有该对称性。对于连续对称变换，其生成元对应守恒量。

---

## 九、核心公式汇总

以下公式优先掌握，重点理解其物理意义和适用条件。

**1. Ehrenfest 定理与守恒量**

<div class="math-display" markdown="0">
\[
\frac{d\langle\hat A\rangle}{dt}
=
\left\langle\frac{\partial\hat A}{\partial t}\right\rangle
+\frac{1}{i\hbar}\langle[\hat A,\hat H]\rangle
\]
</div>

<div class="math-display" markdown="0">
\[
\frac{\partial\hat A}{\partial t}=0,\quad
[\hat A,\hat H]=0
\quad\Longrightarrow\quad
\frac{d\langle\hat A\rangle}{dt}=0
\]
</div>

**2. 对称变换与哈密顿量不变**

<div class="math-display" markdown="0">
\[
|\psi'\rangle=\hat U|\psi\rangle,\qquad
\hat U^\dagger\hat U=\hat I
\]
</div>

<div class="math-display" markdown="0">
\[
\hat A'=\hat U\hat A\hat U^\dagger
\]
</div>

<div class="math-display" markdown="0">
\[
\hat U\hat H\hat U^\dagger=\hat H
\quad\Longleftrightarrow\quad
[\hat U,\hat H]=0
\]
</div>

**3. 连续对称性与生成元**

<div class="math-display" markdown="0">
\[
\hat U(\epsilon)=
e^{-i\epsilon\hat G/\hbar},
\qquad
[\hat G,\hat H]=0
\]
</div>

**4. 宇称变换**

<div class="math-display" markdown="0">
\[
\hat\Pi|\mathbf r\rangle=|-\mathbf r\rangle
\]
</div>

<div class="math-display" markdown="0">
\[
\hat\Pi\hat{\mathbf x}\hat\Pi^\dagger=-\hat{\mathbf x},
\qquad
\hat\Pi\hat{\mathbf p}\hat\Pi^\dagger=-\hat{\mathbf p}
\]
</div>

<div class="math-display" markdown="0">
\[
\hat\Pi^2=\hat I,\qquad
[\hat\Pi,\hat H]=0
\]
</div>

**5. 粒子交换**

<div class="math-display" markdown="0">
\[
\hat T_{12}\psi(\mathbf r_1,\mathbf r_2)
=\psi(\mathbf r_2,\mathbf r_1)
\]
</div>

<div class="math-display" markdown="0">
\[
\hat T_{12}^{\,2}=\hat I,\qquad
\lambda=\pm1
\]
</div>

---

## 十、总结

本节的核心逻辑可以概括为：

<div class="math-display" markdown="0">
\[
\boxed{
\text{对称变换}
\longrightarrow
\text{哈密顿量保持不变}
\longrightarrow
\text{与哈密顿量对易}
\longrightarrow
\text{守恒量}
}
\]
</div>

需要建立的整体认识：

- 对称变换由线性幺正算符描述，保持内积和概率不变。
- 系统具有某种对称性，意味着哈密顿量在相应变换下保持不变。
- 连续对称性的生成元与哈密顿量对易，对应守恒量。
- 宇称变换描述空间反演，宇称本征值为 \(+1\) 或 \(-1\)。
- 粒子交换变换交换全同粒子的状态，其本征值为 \(+1\) 或 \(-1\)，对应对称态和反对称态。

**最重要的理解：对称性描述系统在某种变换下保持不变的性质，而守恒律描述物理量在时间演化中保持不变的性质；两者通过哈密顿量和对易关系联系起来。**
