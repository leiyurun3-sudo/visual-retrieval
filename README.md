# 近重复图像检索 · Visual retrieval

从相册里找一张裁剪图的来源，有两个很容易混淆的需求。整理相册时想知道有没有相似照片，给作品标注出处时还得知道哪一张排在最前。连拍、翻拍和局部裁剪常常让几张图都能通过几何复核。

这里把相似度排序和图像复核分开。先用压缩向量估计每个候选可能达到的最高分，再按需读取原向量。每次查询都会留下读过的行号、复核过的图像和最终匹配，方便回看失败原因。

[交互演示](https://leiyurun3-sudo.github.io/#retrieval) · [决策代码](retrieval.py) · [图片建库与查询](photos.py) · [索引和文档对照](compare.py)

## 从一个查询开始

使用 Python 3.10 或更新版本，在项目目录执行以下命令。前两个示例只用 NumPy，无需下载图片或模型。

```bash
python -m pip install "numpy>=1.24"
python retrieval.py
python compare.py
```

示例中要从前 3 名中找到能通过复核的候选。A 和 B 都能通过。A 的原分为 0.81，只有 B 和 C 的上界超过它，因而 A 最差也排第三。等 B 和 C 都读完，才能确定 B 排在最前。这里的数字用于手算。

| 策略 | 读取的行 | 通过复核 | 返回值适合做什么 |
| --- | --- | --- | --- |
| `member` | A | A | 给出存在匹配的提示 |
| `rank` | A、B、C | B | 找排名最靠前的合格候选 |
| `full` | A 至 E | B | 全量打分对照 |

## 用自己的照片建库

把候选图片放在 `gallery/`，查询图放在目录外。使用 [SSCD 项目](https://github.com/facebookresearch/sscd-copy-detection) 的可信 TorchScript 权重 `sscd_disc_mixup.torchscript.pt`，遵循原项目的使用条款。权重、照片和索引均保留在本地。

```bash
python -m pip install numpy torch pillow opencv-python-headless
python photos.py build gallery images.npz --weights sscd_disc_mixup.torchscript.pt
python photos.py find gallery images.npz --weights sscd_disc_mixup.torchscript.pt --query crop.jpg -k 5 --policy member
```

单图用 SSCD 编码，复核时用 SIFT 特征和 RANSAC 估计单应变换，再比较重叠区域的灰度残差。输出中的 `residuals` 为 null 表示几何证据不足。默认阈值来自本地 [HPatches](https://github.com/hpatches/hpatches-dataset) 变换样例的校准，可通过 `--threshold` 调整。更换数据域时需要在独立样本上重新选阈值。连拍图也可能通过，确认来源仍要检查原图。工具只读照片。

图片数量应不少于 k。建库命令要求新的输出文件。修改图库后请重建索引。文件相对路径和原向量写入索引，分享索引前请留意隐私。

## 一张版画的不同印本

[主页上的交互查询](https://leiyurun3-sudo.github.io/#retrieval) 来自大都会艺术博物馆公开的六张版画图像。取 JP1847 的题签、浪尖、远山和船为查询。原图在四个局部的内积排序中都位列第一，用照片样例选出的固定灰度残差阈值却只接受了题签。打开网页可以对照不同印本，检查召回和复核分别做了什么。

以下命令下载六张 [Met Open Access](https://www.metmuseum.org/policies/image-resources) 公共领域图片并重新计算。权重与照片示例相同。默认输出 `prints.json`，包括各次查询的实际分数、上界、复核残差和读取顺序。为了比较策略，脚本预先计算所有候选的复核结果，再用回调按轨迹读取。程序只在明确指定 `--fetch` 时下载图片。

```bash
python prints.py --fetch --weights sscd_disc_mixup.torchscript.pt
```

## 比较图像索引和文档检索

`compare.py` 支持 NumPy 的 `.npz`。每条查询可以有多个相关候选。默认无参数时生成一份多向量演示数据。

| 数组 | 单向量图像 | 多向量页面 |
| --- | --- | --- |
| `gallery` | N × D | N × P × D |
| `queries` | M × D | M × Q × D |
| `relevant` | M × N，布尔或 0/1 | 同左 |

单向量使用内积，余弦检索需事先归一化。页面对每个查询向量取与各页面块内积的最大值，再求和。输入按相同有效长度分批，填充向量会参与最大值。相关性矩阵模拟固定复核器。提供真实图片时可用 `photos.py` 做视觉复核。

```bash
python compare.py pages.npz --bits 4 -k 5
python -m pip install faiss-cpu
python compare.py images_with_queries.npz --cells 16 --probes 2 -k 5
```

第二条实验对单向量启用 Faiss Flat 和 IVF，建议每个分区至少准备数十个训练向量。这里需要带查询和标签的数组，区别于 `photos.py` 的相册索引。输出分别记录前 k 名集合变化、最终判断变化、候选不足的查询、原分读取和复核次数。基准使用双精度全量内积，同分按行号排序。Faiss 使用单精度且并列处理可能不同。

## 怎么读这些代价

对每个向量按最大绝对值确定量化步长，用重建向量的内积加上查询范数与重建误差范数的乘积构造上界。多向量页面在每个局部上界上做同样的最大值求和。调用 `decide` 时需要为整个候选集提供有效上界，IVF 漏掉的候选也会影响完整图库的答案。

这是便于读代码的内存实现。它在查询时模拟量化并扫描上界，保留原向量，统计决策阶段的读取次数。比较脚本还会额外全量计算一次参考答案。实际部署的索引体积、端到端延迟以及磁盘读写需要单独测量。
