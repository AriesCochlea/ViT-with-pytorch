更新：

在autodl上租了一张RTX 4090，训练速度提升了百倍以上。然后继续调参，某次的训练效果如下：

<img src="result/Figure_7.png" alt="训练效果图 7" width="49%"> <img src="result/Figure_8.png" alt="训练效果图 8" width="49%">

训练集上的表现已经脱离随机状态，而测试集仍然是处于随机乱猜的锯齿状，有点过拟合，继续调参（减小学习率、增加训练轮次、加大权重衰减、进一步减少模型参数规模）：

<img src="result/Figure_9.png" alt="训练效果图 9" width="49%"> <img src="result/Figure_10.png" alt="训练效果图 10" width="49%">

可以看到小数据集上的全参数训练已经开始渐渐脱离随机乱猜的状态。

![](result/Figure_11.png)
但因为训练轮次过多，后期又进入严重的过拟合状态：训练集上准确率已超过70%，而测试集上又变回随机猜测。接下来继续调参几次发现，测试集准确率根本无法超过50%。

最最最核心的问题仍然是数据集太小，无法与模型的权重规模相匹配，
再怎么调参都没用，不过已经达到学习之目的了，所以这个demo就到此为止了。
更多的方法比如数据增强、学习率预热与衰减、梯度裁剪、早停等，见下一个项目。

---
<br><br><br><br><br>


# ViT 复现：An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale

用 PyTorch 复现论文 *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale* 中的 ViT 架构，并应用到 FoodVision Mini（披萨 / 牛排 / 寿司 三类）图像分类任务上。

---

## 项目简介

完整走通了从数据获取到推理预测的全流程：

- **数据**：下载并解压 FoodVision Mini，创建 `DataLoader`
- **模型**：调库实现 ViT（Patch Embedding + Transformer Encoder + 分类头）
- **训练**：从零训练脚本 + 基于预训练 ViT-B/16 的微调脚本
- **工具**：训练曲线可视化、模型保存与加载、自定义图片预测

引入预训练 ViT 之后，小数据集上原本"随机乱猜"的结果被彻底解决，自定义图片预测准确率提升非常明显。

## 实现说明

> 数据集极小、超参数也调得很小，所以直接用本地 CPU 训练——毕竟只是学习型 demo，代码大部分是借助 AI 生成再搞懂的，定位就是入门。也没有使用论文里的学习率预热与衰减、梯度裁剪等方法。

> 以前手撕过 Transformer 轮子，这次直接调库实现 ViT，代码更简洁：
>
> 1. 当前目录已有上次训练保存的模型 → 直接用
> 2. 当前目录已有下载的预训练 ViT 权重 → 跳过前面流程，直接微调
> 3. 两者都没有 → 完整走一遍全部流程

> 最后让 AI 对代码做了一些所谓的性能优化，并提高了鲁棒性。

---

## ViT 原理速览

Transformer 处理的是序列数据，而图像是 2D 网格数据。ViT 的解法很直接：**把图像切成小块，每块当作一个"词"**。

```
输入图像 224×224
  → 切成 16×16 的 patch，得到 14×14 = 196 个 patch
  → 每个 patch 展平成一维向量
  → 线性层投影成 embedding
  → 送入 Transformer Encoder
```



---

## 运行效果

### 一、从零训练（全参数训练，32 轮 / CPU 约 108 分钟）

准确率基本贴着"随机乱猜"的水平震荡，准确率长期在 1/3 附近（三分类）：

![从零训练的 loss / accuracy 曲线](result/Figure_1.png)

*图 1：Loss 与 Accuracy 随 epoch 变化，测试准确率始终在 30%～39% 之间抖动*

终端日志显示模型确实没学到东西，三张自定义图片只蒙对一张：

![从零训练的终端日志](result/Figure_2.png)

*图 2：总耗时 108.34 分钟，平均每轮 203.13 秒；三张图片预测置信度都在 38% 上下*


![从零训练的预测结果](result/Figure_3.png)

*图 3：pizza → sushi、steak → sushi 全部判错，sushi → sushi 是蒙对的*


### 二、预训练模型微调（10 轮 / CPU 约 10 分钟）

同样的数据集，换成 ImageNet-1k 预训练的 ViT-B/16 后曲线立刻变得漂亮，测试准确率稳定在 95% 以上：

![微调的 loss / accuracy 曲线](result/Figure_4.png)

*图 4：损失单调下降，第 4 轮之后测试准确率就稳定在 0.95 左右*

![微调的终端日志](result/Figure_5.png)

*图 5：总耗时 10.49 分钟，平均每轮 62.94 秒，测试准确率最终 0.9667*

![微调的预测结果](result/Figure_6.png)

*图 6：三张自定义图片全部预测正确，置信度 66%～86%*

> 对比结论：小数据集上从零训练 ViT 基本无效，预训练权重才是关键；微调只花 1/10 的时间，效果却从 33% 拉到 96.67%。

---

## 数据集

**FoodVision Mini**，来源：

```
https://github.com/mrdbourke/pytorch-deep-learning/raw/main/data/pizza_steak_sushi_20_percent.zip
```

该数据集对 Food101 中披萨 / 牛排 / 寿司三类全部数据抽取 20% 得到：

| 划分 | 每类 | 合计 |
| --- | --- | --- |
| 训练集 | 150 | 450 |
| 测试集 | 50 | 150 |

## 预训练权重

预训练的 **ViT-Base（ViT-B/16，在 ImageNet-1k 上训练）** 权重：

```
https://download.pytorch.org/models/vit_b_16-c867db91.pth
```

约 330 MiB，下载后命名为 `vit_b_16-c867db91.pth`，与 `ViT.py` 放在同一个文件夹下。文件名里的 `c867db91` 是官方给出的权重版本号。

## 参考资料

- 原论文：<https://arxiv.org/abs/2010.11929v2>
- 官方实现（论文作者，JAX/Flax）：<https://github.com/google-research/vision_transformer>
- PyTorch 复现（社区最常用，lucidrains）：<https://github.com/lucidrains/vit-pytorch>
- Daniel Bourke 的 PyTorch 课程，ViT 章节（08）源码：<https://github.com/mrdbourke/pytorch-deep-learning>（`08_pytorch_paper_replicating/` 目录）
