---
background: /img/bg-sci-log.jpg
categories: learning
layout: post
permalink: /learning/20261214-quantum-uncertainty-principle
subtitle: Experience Sharing
title: "20261214+量子力学的不确定性原理"
math: true
last_modified_at: 2026-12-14
---

# 不确定性原理：从对易关系理解物理量的确定性

## 一、为什么在角动量之后学习不确定性原理？

基本对易关系、本征值与本征态、角动量理论已经建立了算符之间的关系。不确定性原理进一步回答：**两个物理量的不确定性受到怎样的定量限制？**

角动量理论是一个典型例子：不同角动量分量不对易，一般不能同时具有确定值。不确定性原理则给出了相应的定量约束。

这种课程安排体现了知识之间的联系，但角动量并不是推导不确定性原理的必要前提。

---

## 二、什么是不确定性？

不确定性是同一量子态下物理量测量结果的标准差：

<div class="math-display" markdown="0">
\[
\boxed{\Delta A=\sqrt{\langle\hat A^2\rangle-\langle\hat A\rangle^2}}
\]
</div>

其中，期望值表示对大量相同制备的量子系统进行测量所得的统计平均值。

- ΔA = 0：物理量 A 具有确定值，归一化量子态是该算符的本征态。
- ΔA > 0：测量结果存在统计分布。

**不确定性是量子态本身的统计性质，而不是测量仪器的误差。** 即使仪器理想，不确定性仍然可以存在。

---

## 三、广义不确定性原理

两个算符的对易子定义为：

<div class="math-display" markdown="0">
\[
[\hat A,\hat B]=\hat A\hat B-\hat B\hat A
\]
</div>

如果对易子为零，两个算符对易；如果不为零，则两个算符不对易，作用顺序一般会影响结果。

对于具有有限方差、且相关算符乘积有良好定义的量子态，Robertson 不确定性关系为：

<div class="math-display" markdown="0">
\[
\boxed{\Delta A\Delta B\geq\frac{1}{2}\left\lvert\langle[\hat A,\hat B]\rangle\right\rvert}
\]
</div>

该关系可以从希尔伯特空间的内积性质和柯西–施瓦茨不等式推导出来，不需要将其作为独立公设。

**核心：对易子的期望值决定了这一不确定性关系给出的下限。**

---

## 四、位置与动量的不确定性

位置与其共轭动量满足正则对易关系：

<div class="math-display" markdown="0">
\[
\boxed{[\hat x,\hat p_x]=i\hbar I\ne 0}
\]
</div>

其中 I 为单位算符。所谓“非零的正则对易关系”，就是指位置算符与其共轭动量算符不对易。

代入广义不确定性关系，得到：

<div class="math-display" markdown="0">
\[
\boxed{\Delta x\Delta p_x\geq\frac{\hbar}{2}}
\]
</div>

位置与动量的不确定性乘积具有与具体量子态无关的非零下限，因此两者不能同时具有精确值。

从波函数角度理解：位置表象与动量表象之间通过傅里叶变换联系。位置分布越集中，动量分布的最小可能宽度就越大。

满足最小不确定性条件的高斯波包可以取等号；一般量子态的不确定性乘积可以更大。

注意：不同方向的位置与动量可以对易，例如：

<div class="math-display" markdown="0">
\[
[\hat x,\hat p_y]=0
\]
</div>

因此，不能笼统地认为任意位置分量与任意动量分量都不对易。

---

## 五、角动量的不确定性

轨道角动量的基本对易关系为：

<div class="math-display" markdown="0">
\[
[\hat L_x,\hat L_y]=i\hbar\hat L_z
\]
</div>

由此得到：

<div class="math-display" markdown="0">
\[
\boxed{\Delta L_x\Delta L_y\geq\frac{\hbar}{2}\left\lvert\langle\hat L_z\rangle\right\rvert}
\]
</div>

自旋角动量和总角动量也满足相同形式的关系。

与位置和动量不同，角动量不确定性关系右侧取决于具体量子态。例如，当 Lz 的期望值为零时，上述不等式给出的下限为零，但这并不意味着 Lx 和 Ly 的不确定性一定为零。

另一方面：

<div class="math-display" markdown="0">
\[
[\hat L^2,\hat L_z]=0
\]
</div>

因此，可以选择同时具有确定的角动量大小和 z 方向分量的共同本征态。

---

## 六、能量与时间的不确定性关系

常见的能量–时间不确定性关系为：

<div class="math-display" markdown="0">
\[
\Delta E\,\Delta t\geq\frac{\hbar}{2}
\]
</div>

例如，在 Mandelstam–Tamm 关系中，对不显含时间的可观测量 A，在其期望值变化率非零时，特征时间定义为：

<div class="math-display" markdown="0">
\[
\Delta t=\frac{\Delta A}{\left\lvert d\langle\hat A\rangle/dt\right\rvert}
\]
</div>

**时间通常是量子动力学中的参数，而不是与位置算符类似的普通可观测量算符。** 因此，能量–时间关系不能简单地等同于位置–动量关系，也不意味着能量可以暂时不守恒。

---

## 七、常见问题与核心结论

**1. 什么是不确定性原理？**

某些可观测量的不确定性乘积受到量子理论给出的下限约束。

**2. 不确定性是不是仪器误差？**

不是。不确定性描述的是相同制备的量子态的测量结果分布。

**3. 为什么位置和动量不能同时精确确定？**

因为位置与其共轭动量不对易，且对易子为非零常数乘以单位算符，所以不确定性乘积具有固定的非零下限。

**4. 两个算符对易，是否意味着两个物理量一定具有确定值？**

不是。对易的可观测量在通常的共同本征基适用条件下可以同时确定，但只有系统处于相应共同本征态时，两者才同时具有确定值。

**5. 两个算符不对易，是否意味着一定没有共同本征态？**

不是。不对易的算符不能拥有共同的完备本征基，但仍可能拥有部分共同本征态。

**6. 不对易是否意味着不确定性乘积一定具有非零下限？**

不是。对易子不为零，其在某个量子态下的期望值仍可能为零。此时 Robertson 关系给出的下限为零，但不能据此断定两种不确定性均为零。

**7. 不确定性原理是如何推导的？**

利用算符的涨落、希尔伯特空间内积和柯西–施瓦茨不等式推导。

**8. 什么时候位置与动量的不确定性乘积最小？**

满足最小不确定性条件的高斯波包，其不确定性乘积为 ℏ/2。

**9. 不确定性原理与守恒律有何区别？**

两个可观测量之间的对易关系涉及测量相容性及不确定性；不显含时间的可观测量与哈密顿算符的对易关系涉及该物理量是否守恒。

**10. 能量–时间不确定性是否意味着能量不守恒？**

不是。对于不显含时间的哈密顿量，能量可以守恒；量子态仍然可能具有非零的能量标准差。

---

## 八、总结

需要记住的三个核心公式：

<div class="math-display" markdown="0">
\[
\boxed{\Delta A=\sqrt{\langle\hat A^2\rangle-\langle\hat A\rangle^2}}
\]
</div>

<div class="math-display" markdown="0">
\[
\boxed{\Delta A\Delta B\geq\frac12\left\lvert\langle[\hat A,\hat B]\rangle\right\rvert}
\]
</div>

<div class="math-display" markdown="0">
\[
\boxed{\Delta x\Delta p_x\geq\frac{\hbar}{2}}
\]
</div>

- 不确定性是量子态的统计性质，而非仪器误差。
- 对易意味着可以选择共同本征态，不意味着任意态都具有确定值。
- 不对易不一定意味着存在与量子态无关的非零不确定性下限。
- 位置与共轭动量具有固定的非零不确定性乘积下限。

**核心：对易关系揭示物理量之间的相容性，不确定性原理进一步给出物理量统计涨落之间的定量约束。**
