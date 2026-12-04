import math
import os
import shutil
import subprocess
import time
import zipfile
from datetime import datetime
from pathlib import Path
import matplotlib.pyplot as plt
import requests
import torch
import torch.nn.functional as F  # 提供 F.unfold，用于把图像切成不重叠的 patch 序列
from PIL import Image  # 读取留出图片做推理用
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.datasets.folder import IMG_EXTENSIONS, has_file_allowed_extension
import torchvision  # 提供 models.vit_b_16 与 ViT_B_16_Weights，用于加载预训练 ViT-B/16
from torchinfo import summary





# 超参数
BATCH_SIZE = 8
LEARNING_RATE = 0.001
EPOCHS = 32
NUM_WORKERS = 0  # 数据加载子进程数
IMG_SIZE = 224  # 图像的尺寸（来自 ViT 论文中的表3）
PATCH_SIZE = 16  # 每个 patch 的大小为 16x16 像素
ViT_L_DIM = 1024  # 每个 patch 展平为 768 维后再升维为 1024
MLP_DIM = 2048  # 原论文为 4096
NUM_HEADS = 4  # 原论文为 16
NUM_LAYERS = 4  # 原论文为 24
DROPOUT = 0
WEIGHT_DECAY = 0.1  # ViT论文第4.1节和表3为0.3

# 确保图像大小能被patch大小整除（用 raise 而不是 assert：python -O 运行时会去掉 assert）
if IMG_SIZE % PATCH_SIZE != 0:
    raise ValueError(f"图像尺寸 {IMG_SIZE} 必须能被 patch 大小 {PATCH_SIZE} 整除")

# 数据集下载链接
DATA_URL = "https://github.com/mrdbourke/pytorch-deep-learning/raw/main/data/pizza_steak_sushi_20_percent.zip"
# 所有数据的根目录
data_path = Path("data/")    
# 数据集解压后的目录                 
image_path = data_path / "pizza_steak_sushi"  
train_dir = image_path / "train"
test_dir = image_path / "test"

# 预训练 ViT-Base（ViT-B/16，ImageNet-1k）权重的下载链接、文件名和本地存放位置
PRETRAINED_WEIGHTS_URL = "https://download.pytorch.org/models/vit_b_16-c867db91.pth"
PRETRAINED_WEIGHTS_FILE = "vit_b_16-c867db91.pth"
SCRIPT_DIR = Path(__file__).resolve().parent       # ViT.py 所在的文件夹
PRETRAINED_WEIGHTS_PATH = SCRIPT_DIR / PRETRAINED_WEIGHTS_FILE
SCRATCH_MODEL_PATH = SCRIPT_DIR / "vit_model.pth"  # 从头训练时保存的模型
# 权重的准确字节数（服务器返回的 Content-Length）；用它判断本地文件是否完整，
# 半截文件才不会被 is_file() 误判成“已下载好”，下次运行会从断点接着下
PRETRAINED_WEIGHTS_SIZE = 346_328_529
DOWNLOAD_MAX_ATTEMPTS = 5  # 单次运行内最多重试几次（每次都从断点续传）
# 下载用 curl 而不是 requests：同一条链接实测 curl 秒回 200/206，
# 而 Python 的 OpenSSL 连接经常收不到响应（ReadTimeout / 握手超时），
# 这是两条 TLS 栈在这张网上的差别，应用层改不动。
# Windows 上可执行文件叫 curl.exe，Linux/macOS 上叫 curl，用 which 取名两边都能跑
CURL_EXECUTABLE = shutil.which("curl.exe") or shutil.which("curl") or "curl"
# 微调轮数与学习率：主干已冻结，只训练新的分类头，几轮即可收敛
FINETUNE_EPOCHS = 10
FINETUNE_LR = 0.0001

# 预训练模型配套的官方变换：Resize(256) + CenterCrop(224) + ToTensor + ImageNet 标准化。
# 微调和推理都必须用同一套预处理，输入数值的分布才能和预训练时保持一致。
PRETRAINED_TRANSFORMS = torchvision.models.ViT_B_16_Weights.DEFAULT.transforms()



# 统一用 torch.device 管理设备，后续模型、损失函数和批次数据都搬到同一设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
pin_memory = device.type == "cuda"  # 只有使用 GPU 时锁页内存才有意义
print("Using device:", device)


# CPU 下只开一半逻辑核：超线程共享物理核，开满反而互相抢核更慢
# （本机 16 逻辑核实测：8 线程 2.87s/步，16 线程 3.43s/步）
if device.type == "cuda":
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
else:
    torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
# 允许矩阵乘法使用更快的近似实现（GPU 上为 TF32 等），速度更快但数值会有微小偏差
torch.set_float32_matmul_precision("high")


torch.manual_seed(42)








# DataLoader 的每个 worker 是独立进程，会继承主进程的线程设置（CPU 下是全部核心）。
# 多个 worker 各自开满线程会互相抢核、反而更慢，所以统一压到 1 个线程。
# 该函数必须定义在模块级：Windows spawn 会按“模块名 + 函数名”去子进程里查找它，
# 若定义在 if __name__ 守卫内，子进程导入时就找不到，会直接报 pickle 错误。
def worker_init_fn(worker_id: int) -> None:
    torch.set_num_threads(1)


def is_image_file(path: Path) -> bool:
    """判断 path 是不是 ImageFolder 会收录的图片文件。

    用 torchvision 自己的 IMG_EXTENSIONS + has_file_allowed_extension 判断，
    而不是只认 "*.jpg"：ImageFolder 还接受 .jpeg/.png/.bmp 等，且扩展名大小写不敏感。
    两边规则一致，"数据集是否完整"的判断和"留出图片"的挑选才不会跟 ImageFolder 打架。
    """
    return path.is_file() and has_file_allowed_extension(path.name, IMG_EXTENSIONS)



# ==============================================================
# 预训练权重工具（迁移学习：下载 -> 加载 -> 冻结主干 -> 更换分类头）
# ==============================================================

def download_pretrained_weights(
        target_path: Path = PRETRAINED_WEIGHTS_PATH) -> Path:
    """把 ViT-B/16 的预训练权重下载到 target_path（默认与本文件同文件夹）。

    没有直接用 torchvision 的 weights=... 自动下载，是因为它会把文件存到
    用户目录下的 torch 缓存（~/.cache/torch/hub/checkpoints）；
    本代码希望权重就放在项目文件夹里，方便离线复用、也方便用文件是否存在来判断流程走向。

    参数:
        target_path: 权重文件的保存路径。

    返回:
        权重文件路径。
    """
    # 只要字节数对得上就直接复用；半截文件留给下面的 curl -C - 续传
    if target_path.is_file():
        if target_path.stat().st_size == PRETRAINED_WEIGHTS_SIZE:
            print(f"[INFO] 预训练权重已存在，无需下载：{target_path}")
            return target_path
        print(f"[INFO] 发现未下完的权重（{target_path.stat().st_size} 字节），从断点续传。")

    print(f"[INFO] 正在下载预训练权重：{PRETRAINED_WEIGHTS_URL}")
    for attempt in range(1, DOWNLOAD_MAX_ATTEMPTS + 1):
        # 每次都启动新的 curl 进程：-C - 会重新读已下字节数再从断点续传，
        # 所以上一次断在哪个字节都无所谓，不会从头重下 330 MB
        result = subprocess.run(
            [CURL_EXECUTABLE, "-L", "-C", "-", "-o", str(target_path),
             PRETRAINED_WEIGHTS_URL],
            check=False)
        if result.returncode == 0 and target_path.stat().st_size == PRETRAINED_WEIGHTS_SIZE:
            print(f"[INFO] 预训练权重已保存：{target_path}")
            return target_path
        print(f"[WARN] 第 {attempt}/{DOWNLOAD_MAX_ATTEMPTS} 次下载未完成"
              f"（curl 退出码 {result.returncode}），续传重试……")

    raise RuntimeError(f"预训练权重下载失败：已尝试 {DOWNLOAD_MAX_ATTEMPTS} 次")


def build_pretrained_vit(num_classes: int,
                         weights_path: Path = PRETRAINED_WEIGHTS_PATH) -> nn.Module:
    """构建用于微调的预训练 ViT-B/16。

    1. 用 torchvision.models.vit_b_16 建一个 ViT-B/16 结构（weights=None，不联网）；
    2. 载入本地的预训练权重文件；
    3. 冻结基础参数（requires_grad = False）；
    4. 把 1000 类的分类头换成自己的类别数。

    参数:
        num_classes: 自己的类别数（本数据集为 3：披萨/牛排/寿司）。
        weights_path: 本地预训练权重文件路径。

    返回:
        已冻结主干、换好分类头、并搬到目标设备上的模型。
    """
    # 步骤 1：建一个空的 ViT-B/16（不会联网），再把本地下载好的权重手动载入，
    #         这样权重就固定放在本文件夹里
    pretrained_vit = torchvision.models.vit_b_16(weights=None)
    # weights_only=True：只反序列化张量，不执行 pickle 中的任意对象，更安全
    # （PyTorch 2.6 起这是默认值，显式写出可让新旧版本行为一致）
    state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
    pretrained_vit.load_state_dict(state_dict)
    print(f"[INFO] 已载入预训练权重：{weights_path.name}")

    # 步骤 2：冻结基础参数——requires_grad=False 的参数不算梯度，也不会被优化器更新
    for parameter in pretrained_vit.parameters():
        parameter.requires_grad = False

    # 步骤 3：更换分类头。原头的输入维度是 ViT-Base 的 embedding 维度 768，
    #         输出维度换成我们自己的类别数；新头默认 requires_grad=True，只有它会被训练。
    #         输入维度从原头读出来而不是写死 768，换成别的 ViT 变体也不会错
    in_features = pretrained_vit.heads.head.in_features
    pretrained_vit.heads = nn.Linear(in_features=in_features, out_features=num_classes)

    return pretrained_vit.to(device)








# ==============================================================
# 第一部分：下载数据集（本地已存在则跳过下载）
# ==============================================================

# Windows 下 DataLoader 的 num_workers > 0 会用 spawn 启动子进程，子进程会重新
# import 本文件；若执行代码裸在模块顶层，就会被再执行一遍（进而递归创建进程）。
# 放进 if __name__ == "__main__" 后，子进程导入时 __name__ 为 "__mp_main__"，
# 这里整段不会执行，只有主进程会真正跑下载、建模和训练。
if __name__ == "__main__":

    # 本地没有 train 目录就下载并解压，有就跳过
    if train_dir.is_dir():
        print(f"[INFO] 数据集已存在于 {image_path}，跳过下载。")
    else:
        print(f"[INFO] 正在下载数据集：{DATA_URL}")
        image_path.mkdir(parents=True, exist_ok=True)
        zip_path = image_path / "pizza_steak_sushi_20_percent.zip"
        zip_path.write_bytes(requests.get(DATA_URL).content)

        print(f"[INFO] 正在解压：train/ -> {train_dir}，test/ -> {test_dir}")
        with zipfile.ZipFile(zip_path) as zip_ref:
            zip_ref.extractall(image_path)  # zip 里就是 train/ 和 test/，直接解到 image_path

        zip_path.unlink()  # 解压完删掉压缩包
        print(f"[INFO] 数据集准备完成：{image_path}")


    # ==============================================================
    # 第二部分：查看数据集的基本情况
    # ==============================================================
    # 收集所有训练/测试图片的路径（*/* 表示"任意子文件夹下的任意文件"，
    # 再用 is_image_file 筛出 ImageFolder 认可的那些图片）
    train_data_paths = [p for p in Path(train_dir).glob("*/*") if is_image_file(p)]
    test_data_paths = [p for p in Path(test_dir).glob("*/*") if is_image_file(p)]

    # 提前给出清晰错误，避免后续 DataLoader 抛出难懂的信息
    if not train_data_paths or not test_data_paths:
        raise RuntimeError(
            f"数据集不完整：train={len(train_data_paths)} 张，"
            f"test={len(test_data_paths)} 张，请检查 {image_path}"
        )

    print(f"[INFO] 训练图片数量：{len(train_data_paths)} 张")
    print(f"[INFO] 测试图片数量：{len(test_data_paths)} 张")



    # ==============================================================
    # 第三部分：数据变换（transforms）与 DataLoader
    # ==============================================================

    # ---------- 3.1 挑出留出图片：每个类别第一张，全程不参与训练 ----------
    def pick_heldout_images(train_root: Path):
        """从训练集每个类别文件夹里各挑第一张图片，作为从头到尾不参与训练的留出样本。

        参数:
            train_root: 训练集根目录，其下每个子文件夹代表一个类别。

        返回:
            (paths, true_names)：图片路径列表与对应的真实类别名列表。
        """
        # 与 ImageFolder 的 find_classes 一致：按“文件夹名字符串”排序
        # （直接排 Path 在 Windows 上按小写化后的全路径比较，大小写混合时顺序会不同）
        class_dirs = sorted((p for p in train_root.iterdir() if p.is_dir()), key=lambda p: p.name)
        if not class_dirs:
            raise RuntimeError(f"训练集目录下没有类别子文件夹：{train_root}")

        paths, true_names = [], []
        for class_dir in class_dirs:
            # 与 ImageFolder 内部的 sorted(fnames) 保持一致：扩展名规则用 is_image_file
            # （不只认 *.jpg，且大小写不敏感），排序按“文件名”字符串，
            # 这样“第一张”就是 ImageFolder 里的第一张，剔除时才能精确对上
            images = sorted((p for p in class_dir.iterdir() if is_image_file(p)),
                            key=lambda p: p.name)
            if not images:
                raise RuntimeError(f"类别目录里没有图片：{class_dir}")
            paths.append(images[0])
            true_names.append(class_dir.name)
        return paths, true_names


    heldout_paths, heldout_true_names = pick_heldout_images(Path(train_dir))
    # 统一用绝对路径做集合：过滤样本时不受相对路径写法的影响
    heldout_path_set = {p.resolve() for p in heldout_paths}
    for heldout_path, heldout_name in zip(heldout_paths, heldout_true_names):
        print(f"[INFO] 留出图片：{heldout_path.name}（真实类别：{heldout_name}）")


    # 手动创建变换管道：
    # 1. Resize：把所有图片统一缩放到 224x224（模型要求输入尺寸一致）
    # 2. ToTensor：把 PIL 图片转换成 PyTorch 张量，像素值自动缩放到 0~1 之间
    manual_transforms = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
    ])
    print(f"[INFO] 变换管道：{manual_transforms}")


    def build_image_datasets(
        train_dir: str | Path,          # 训练集目录路径
        test_dir: str | Path,           # 测试集目录路径
        transform: transforms.Compose,  # 要对数据执行的变换
        exclude_paths: set | None = None  # 要从训练集中剔除的图片绝对路径集合
    ):
        """建立训练/测试的 ImageFolder，校验类别顺序，并把留出图片从训练集里剔除。

        参数:
            train_dir: 训练集目录路径。
            test_dir: 测试集目录路径。
            transform: 要对数据执行的变换（之后还可以整体替换，见微调部分）。
            exclude_paths: 需要从训练集中剔除的图片绝对路径集合（留出图片）。

        返回:
            元组 (train_data, test_data, class_names)。
        """
        # ImageFolder 会把"每个子文件夹"当成一个类别，自动生成标签
        train_data = datasets.ImageFolder(train_dir, transform=transform)
        test_data = datasets.ImageFolder(test_dir, transform=transform)

        # 获取类别名称（例如 ["pizza", "steak", "sushi"]）
        class_names = train_data.classes
        # 训练集和测试集的类别及顺序必须一致，否则同一个标签编号可能代表不同类别
        if class_names != test_data.classes:
            raise ValueError(
                f"训练集与测试集类别不一致：{class_names} != {test_data.classes}"
            )

        # 把留出图片从训练集里剔除：只改内存中的样本列表，磁盘上的文件和位置保持原样。
        # ImageFolder 的 __len__ 和 __getitem__ 都基于 samples，所以改 samples 就生效；
        # targets 只是与 samples 并行的标签列表，也要同步更新，避免两者长度不一致。
        if exclude_paths:
            kept_samples = [
                (sample_path, target)
                for sample_path, target in train_data.samples
                if Path(sample_path).resolve() not in exclude_paths
            ]
            removed = len(train_data.samples) - len(kept_samples)
            if removed != len(exclude_paths):
                raise RuntimeError(
                    f"只剔除了 {removed} 张留出图片，预期 {len(exclude_paths)} 张，"
                    "请检查挑图逻辑与 ImageFolder 的遍历顺序是否一致"
                )
            train_data.samples = kept_samples
            # targets 与 samples 是并行列表，必须同步更新，否则标签会错位；
            # 新版 torchvision 已没有 imgs 属性（旧版也只是 samples 的别名），不必再赋值
            train_data.targets = [target for _, target in kept_samples]
            print(f"[INFO] 已从训练集剔除 {removed} 张留出图片，"
                  f"参与训练的样本剩余 {len(kept_samples)} 张")

        return train_data, test_data, class_names


    def build_dataloaders(
        train_data: datasets.ImageFolder,
        test_data: datasets.ImageFolder,
        batch_size: int,               # 每个批次的样本数量
        num_workers: int = NUM_WORKERS,  # 加载数据的子进程数量
    ):
        """把已经建好的两个 ImageFolder 包装成 DataLoader。

        参数:
            train_data: 训练集（会打乱顺序）。
            test_data: 测试集（不打乱）。
            batch_size: 每个批次的样本数。
            num_workers: 每个 DataLoader 的工作进程数量。

        返回:
            元组 (train_dataloader, test_dataloader)。
        """
        # 把数据集包装成 DataLoader
        train_dataloader = DataLoader(
            train_data,
            batch_size=batch_size,
            shuffle=True,                          # 训练时打乱数据，防止模型死记硬背顺序
            num_workers=num_workers,
            pin_memory=pin_memory,                 # GPU 训练时配合 non_blocking 加速传输
            persistent_workers=num_workers > 0,    # 多进程加载时避免每个 epoch 重建进程
            worker_init_fn=worker_init_fn,         # 每个 worker 只开 1 个线程，避免抢核
        )
        test_dataloader = DataLoader(
            test_data,
            batch_size=batch_size,
            shuffle=False,                         # 测试时不需要打乱
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=num_workers > 0,
            worker_init_fn=worker_init_fn,         # 同上，测试集 loader 也需要
        )

        return train_dataloader, test_dataloader


    def create_dataloaders(
        train_dir: str | Path,          # 训练集目录路径
        test_dir: str | Path,           # 测试集目录路径
        transform: transforms.Compose,  # 要对数据执行的变换
        batch_size: int,               # 每个批次的样本数量
        num_workers: int = NUM_WORKERS,  # 加载数据的子进程数量
        exclude_paths: set | None = None  # 要从训练集中剔除的图片绝对路径集合
    ):
        """一步完成“建 ImageFolder + 剔除留出图片 + 包装 DataLoader”。

        调用方式与以前一致；内部拆成 build_image_datasets + build_dataloaders，
        方便微调时复用同一份数据集、只换变换（避免把目录再扫一遍）。

        参数:
            train_dir: 训练集目录路径。
            test_dir: 测试集目录路径。
            transform: 要对数据执行的变换（如图像缩放、转张量等）。
            batch_size: 每个批次的样本数。
            num_workers: 每个 DataLoader 的工作进程数量。
            exclude_paths: 需要从训练集中剔除的图片绝对路径集合（留出图片）。

        返回:
            元组 (train_dataloader, test_dataloader, class_names)，
            class_names 是类别名称列表。
        """
        train_data, test_data, class_names = build_image_datasets(
            train_dir, test_dir, transform, exclude_paths)
        train_dataloader, test_dataloader = build_dataloaders(
            train_data, test_data, batch_size, num_workers)

        return train_dataloader, test_dataloader, class_names


    # 创建数据加载器（使用上面定义好的变换管道和超参数）
    train_dataloader, test_dataloader, class_names = create_dataloaders(
        train_dir=train_dir,
        test_dir=test_dir,
        transform=manual_transforms,
        batch_size=BATCH_SIZE,
        exclude_paths=heldout_path_set,  # 留出图片不会进入任何训练批次
    )

    # 挑图时读到的类别名必须和 ImageFolder 的 classes 顺序一致，否则"真实类别"会标错
    if heldout_true_names != class_names:
        raise RuntimeError(
            f"留出图片的类别顺序 {heldout_true_names} 与数据集类别 {class_names} 不一致"
        )

    # 打印实际参与训练的样本数，确认留出图片确实被剔除了
    print(f"[INFO] 训练集实际参与训练：{len(train_dataloader.dataset)} 张")


    # ==============================================================
    # 第四部分：取出一个批次的数据，检查形状是否正确
    # ==============================================================
    # iter() 把 DataLoader 变成迭代器，next() 取出第一个批次
    image_batch, label_batch = next(iter(train_dataloader))

    # 期望形状：[batch_size, color_channels, height, width] = [BATCH_SIZE, 3, 224, 224]（当前为 8）
    print(f"[INFO] 图像批次形状：{image_batch.shape}")
    print(f"[INFO] 标签批次形状：{label_batch.shape}")
    print(f"[INFO] 类别名称：{class_names}")

    # 统计训练集每个类别“实际参与训练”的图片数量。
    # 直接数 dataset.targets（内存里的标签列表）：比再去磁盘 glob 一遍更准
    # （磁盘上还留着 3 张留出图片，按磁盘数会多算），也不会产生重复 I/O
    print("[INFO] 训练集各类别实际参与训练的图片数量：")
    for class_idx, class_name in enumerate(class_names):
        num_images = train_dataloader.dataset.targets.count(class_idx)
        print(f"  {class_name}: {num_images} 张")



    # 数据准备工作到此结束，下一步就可以开始搭建 ViT 模型了











    class PatchEmbedding(nn.Module):
        """将2D输入图像转换为1D序列的可学习embedding（嵌入、向量表示）向量。

        原论文（3.1节，公式 1）的做法：先把图像切成 N 个不重叠的 patch 并展平成序列，
        再用一个可训练的线性投影（nn.Linear）把每个 patch 映射到 embedding_dim 维。
        切块+展平用 PyTorch 内置的 F.unfold 一步完成（无需额外安装库），
        它和 Conv2d（kernel_size=stride=patch_size）在数学上完全等价。

        参数:
            in_channels (int): 输入图像的颜色通道数，默认为3。
            patch_size (int): 用于将输入图像转换为patch的大小，默认为16。
            embedding_dim (int): 将图像转换为的embedding（嵌入、向量表示）大小。
        """

        def __init__(self, in_channels: int = 3, patch_size: int = 16, embedding_dim: int = 768):
            super().__init__()  

            # 每个 patch 展平后的维度 = 通道数 x patch高 x patch宽 = 3 x 16 x 16 = 768，
            # 这就是 nn.Linear 的输入特征数
            self.in_channels = in_channels
            self.patch_size = patch_size
            patch_dim = in_channels * patch_size * patch_size

            # 可训练的线性投影（对应论文公式 1 里的矩阵 E）：
            # 把每个 768 维的展平 patch 映射成 embedding_dim 维的 embedding 向量
            self.projection = nn.Linear(
                in_features=patch_dim,      # 每个 patch 展平后的维度：3*16*16 = 768
                out_features=embedding_dim, # 投影后的 embedding 维度
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # 输入 x 的形状：[batch, 3, 224, 224]
            # 输入应为 [batch, channels, height, width]，且高宽一致
            if x.ndim != 4 or x.shape[-1] != x.shape[-2]:
                raise ValueError(f"输入必须是正方形图像批次 [B,C,H,W]，当前形状：{tuple(x.shape)}")
            # 通道数不匹配时提前报错，否则会一直拖到 nn.Linear 抛出难懂的矩阵形状错误
            if x.shape[1] != self.in_channels:
                raise ValueError(
                    f"输入通道数 {x.shape[1]} 与 PatchEmbedding 设置的 {self.in_channels} 不一致")
            image_resolution = x.shape[-1]
            if image_resolution % self.patch_size != 0:
                raise ValueError(
                    f"输入尺寸 {image_resolution} 必须能被 patch 大小 {self.patch_size} 整除")

            # 1) 切块并展平（unfold 一步完成）：
            #    unfold 会以 patch_size x patch_size 的窗口在图像上滑动，
            #    步长等于 patch_size，保证窗口互不重叠、不漏块，
            #    把每个窗口内的像素展开成一个向量按列摆好：
            #    [batch, 3, 224, 224] -> [batch, 3*16*16=768, 14*14=196]
            #    第 1 维：每个 patch 展平后的 768 维向量（R平面、G平面、B平面依次排列）
            #    第 2 维：196 个 patch，按“先从左到右、再从上到下”的阅读顺序排列
            x = F.unfold(x, kernel_size=self.patch_size, stride=self.patch_size)

            # 2) 调整维度顺序：把“patch 序号”换到第 1 维，
            #    [batch, 768, 196] -> [batch, 196, 768]，
            #    变成 Transformer 期望的“序列长度 x 向量维度”格式
            x = x.permute(0, 2, 1)

            # 3) 线性投影：对每个 768 维的 patch 向量做同一个 nn.Linear 映射。
            #    [batch, 196, 768] -> [batch, 196, embedding_dim]
            #    nn.Linear 会自动作用在最后一维上，前两维 (batch, patch 序号) 原样保留，
            #    相当于对 196 个 patch 各自独立地做一次相同的投影
            x = self.projection(x)

            return x




    # ==============================================================
    # 第五部分：组装完整的 ViT 模型
    # ==============================================================


    # 1. 创建一个继承自 nn.Module 的类
    class ViT(nn.Module):
        """完整的 Vision Transformer 架构（结构遵循 ViT-Large/16，默认超参数按小数据集和 CPU 做了缩小）。

        整体流程对应论文的四个公式：
        公式 1：图像切块+嵌入 -> 拼接 CLS 标记 -> 加位置编码 -> dropout
        公式 2、3：Transformer 编码器（多头自注意力 + MLP，含残差连接）
        公式 4：LayerNorm + 线性分类头

        参数:
            img_size (int): 输入图像的分辨率（边长），默认224。
            in_channels (int): 输入图像的颜色通道数，默认3。
            patch_size (int): 每个patch的边长，默认16。
            embedding_dim (int): 每个token的embedding维度 D，默认1024（与 ViT-Large 相同）。
            mlp_dim (int): 编码器里MLP隐层的维度，默认2048（原论文 ViT-Large 为4096）。
            num_heads (int): 多头注意力的头数，默认4（原论文 ViT-Large 为16）。
            num_layers (int): Transformer编码器堆叠的层数，默认8（原论文 ViT-Large 为24）。
            dropout (float): 编码器和embedding的dropout比例。
            num_classes (int): 分类头输出的类别数，默认1000（ImageNet），
                               实际使用时传入 len(class_names)。
        """

        # 2. 初始化
        def __init__(self,
                     img_size: int = IMG_SIZE,            # 训练分辨率，论文表 3
                     in_channels: int = 3,                # 输入图像颜色通道数（RGB=3）
                     patch_size: int = PATCH_SIZE,        # patch 大小
                     embedding_dim: int = ViT_L_DIM,      # 隐藏维度 D（原论文 ViT-Large=1024）
                     mlp_dim: int = MLP_DIM,              # MLP 隐层维度（原论文 4096，这里缩到 2048）
                     num_heads: int = NUM_HEADS,          # 注意力头数（原论文 16，这里 4）
                     num_layers: int = NUM_LAYERS,        # 编码器层数（原论文 24，这里 8）
                     dropout: float = DROPOUT,            # dropout 比例
                     num_classes: int = 1000):            # 分类数，默认 ImageNet 的 1000 类
            super().__init__()  # 继承 nn.Module 必须调用父类初始化

            # 3. 提前检查不合法的模型配置，让错误在初始化时就暴露
            if img_size % patch_size != 0:
                raise ValueError(f"图像尺寸 {img_size} 必须能被 patch 大小 {patch_size} 整除")
            if embedding_dim % num_heads != 0:
                raise ValueError("embedding_dim 必须能被 num_heads 整除")
            if num_classes <= 0:
                raise ValueError("num_classes 必须是正整数")

            # 保存输入规格，forward 里据此提前拦截分辨率不匹配的输入
            self.img_size = img_size
            self.in_channels = in_channels
            self.num_patches = (img_size * img_size) // patch_size ** 2

            # 4. patch 嵌入层：
            #    [batch, 3, 224, 224] -> [batch, 196, embedding_dim=1024]
            self.patch_embedding = PatchEmbedding(in_channels=in_channels,
                                                  patch_size=patch_size,
                                                  embedding_dim=embedding_dim)

            # 5. 可学习的 CLS 标记向量（公式 1）：形状 [1, 1, 1024]，训练时对全批次共享。
            #    初始化与 torchvision 的 ViT 一致用全零；lucidrains 版用 torch.randn，尺度大得多
            self.class_embedding = nn.Parameter(torch.zeros(1, 1, embedding_dim))

            # 6. 可学习的位置编码矩阵（公式 1）：
            #    序列长度 = 196 个 patch + 1 个 CLS = 197，形状 [1, 197, 1024]，同样全批次共享。
            #    用小方差初始化（std=0.02，与 torchvision / timm 的实践一致），
            #    避免初始位置编码尺度过大、盖过 patch 本身的特征
            self.position_embedding = nn.Parameter(
                torch.empty(1, self.num_patches + 1, embedding_dim).normal_(std=0.02))

            # 7. embedding 后的 dropout（论文附录 B.1：patch、位置、CLS 拼接并相加后做一次）
            self.embedding_dropout = nn.Dropout(p=dropout)

            # 8. Transformer 编码器（公式 2、3）——直接调库，不手写 MSA/MLP：
            #    一层 TransformerEncoderLayer = 多头自注意力 + MLP + 残差连接 + LayerNorm；
            #    norm_first=True 表示 LayerNorm 放在注意力/MLP 之前（Pre-LN），
            #    与原论文公式的顺序一致（x + MSA(LN(x))，x + MLP(LN(x))）；
            #    batch_first=True 表示输入张量的维度顺序是 [batch, 序列长度, 维度]。
            #    TransformerEncoder 把 NUM_LAYERS 层这样的层堆叠起来（本代码 8 层）
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=embedding_dim,   # 每个 token 的维度 D
                nhead=num_heads,         # 注意力头数
                dim_feedforward=mlp_dim, # MLP 隐层维度
                dropout=dropout,         # 注意力和 MLP 内部的 dropout
                activation="gelu",        # 激活函数，论文 3.1 节：MLP 使用 GELU
                batch_first=True,        # 输入形状为 [batch, 序列长度, 维度]
                norm_first=True,         # Pre-LN 结构，匹配论文公式
            )
            self.transformer_encoder = nn.TransformerEncoder(
                encoder_layer=encoder_layer,
                num_layers=num_layers,   # 堆叠 NUM_LAYERS 层（本代码 8 层）
                # norm_first=True 时嵌套张量优化本来就不会启用，显式关掉可避免
                # “enable_nested_tensor is True, but self.use_nested_tensor is False” 的 UserWarning
                enable_nested_tensor=False,
            )

            # 9. 分类头（公式 4）：先 LayerNorm 再 Linear。
            #    注意 Linear 可以直接接收 [batch, 1024] 的输入，不用先 flatten，
            #    因为我们只取 CLS 一个 token，它本身就是一维向量
            self.classifier = nn.Sequential(
                nn.LayerNorm(normalized_shape=embedding_dim),  # 公式 4 里的 LayerNorm
                nn.Linear(in_features=embedding_dim,          # 1024
                          out_features=num_classes),           # 映射到分类数，输出未归一化的 logits
            )

        # 10. 前向传播：把上面搭好的积木按公式 1 -> 2/3 -> 4 的顺序串起来
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # 输入 x 的形状：[batch, 3, 224, 224]

            # 11. 校验输入规格：位置编码按构建时的 img_size 生成，
            #     尺寸不一致会拖到后面位置编码相加时才抛出难懂的广播错误，这里提前拦截
            if x.ndim != 4 or x.shape[-2] != self.img_size or x.shape[-1] != self.img_size:
                raise ValueError(
                    f"输入必须是 [batch, {self.in_channels}, {self.img_size}, {self.img_size}] "
                    f"的张量，当前形状：{tuple(x.shape)}"
                )

            # 12. 取出批次大小，后面复制 CLS 标记时要用
            batch_size = x.shape[0]

            # 13. patch 嵌入（公式 1 第一步）：
            #     [batch, 3, 224, 224] -> [batch, 196, 1024]
            x = self.patch_embedding(x)

            # 14. 复制 CLS 标记到批次大小并拼接到序列最前面（公式 1 第二步）：
            #     class_embedding 形状 [1,1,1024] -> expand 成 [batch,1,1024]，
            #     再和 patch 序列在第 1 维（序列长度）上拼接：
            #     [batch, 196, 1024] + [batch, 1, 1024] -> [batch, 197, 1024]
            class_token = self.class_embedding.expand(batch_size, -1, -1)  # -1 表示“保持原样，自动推断”
            x = torch.cat((class_token, x), dim=1)

            # 15. 加位置编码（公式 1 第三步）：形状 [1,197,1024] 直接广播到 [batch,197,1024]，
            x = self.position_embedding + x

            # 16. embedding dropout（附录 B.1）：
            #     [batch, 197, 1024] -> [batch, 197, 1024]，形状不变，训练时随机丢弃部分分量
            x = self.embedding_dropout(x)

            # 17. 过 Transformer 编码器（公式 2、3，堆叠了 NUM_LAYERS 层）：
            #     [batch, 197, 1024] -> [batch, 197, 1024]，
            #     每个 token 都反复“环视”其他所有 token，融合全局信息
            x = self.transformer_encoder(x)

            # 18. 只取序列第 0 个位置（CLS 标记）的输出作为整张图的表示（公式 4）：
            #     [batch, 197, 1024] -> [batch, 1024]
            x = x[:, 0]

            # 19. 分类头：LayerNorm + Linear（公式 4）：
            #     [batch, 1024] -> [batch, num_classes]，输出每个类别的原始分数（logits）
            x = self.classifier(x)

            return x







    # ==============================================================
    # 第六部分：通用工具函数（参数统计、训练循环、作图、单图推理）
    # ==============================================================

    # 损失函数没有可学习参数，但作为 nn.Module 也统一放到设备上；
    # 从零训练和微调共用同一个损失函数
    loss_fn = nn.CrossEntropyLoss().to(device)


    def report_params(model: nn.Module, tag: str) -> None:
        """打印模型的总参数量、可训练参数量与不可训练参数量。

        参数:
            model: 要统计的模型。
            tag: 打印时显示的模型名称，用来区分“从零训练”和“微调”。
        """
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        non_trainable_params = total_params - trainable_params
        ratio = trainable_params / total_params * 100 if total_params else 0.0

        print(f"\n[INFO] {tag}")
        print(f"  Total params: {total_params:,}")
        print(f"  Trainable params: {trainable_params:,}（{ratio:.2f}%）")
        print(f"  Non-trainable params: {non_trainable_params:,}")
        # float32 参数约占 4 字节/个，梯度与 Adam 状态还需额外内存
        print(f"  仅参数本身约占内存：{total_params * 4 / 1024**3:.2f} GiB")

        # 统计行和逐层参数表之间留一个空行：两块内容各自成段，不会糊在一起
        print()

        # 装了 torchinfo 就再打一张逐层参数表：输出形状、参数量、是否可训练
        # （summary 会真的跑一次前向，只在打印参数时执行一次，对总训练耗时没有影响）
        if summary is not None:
            # 优先用模型自己声明的输入规格（本文件的 ViT 用 img_size，
            # torchvision 的 ViT 用 image_size），都没有才回落到 IMG_SIZE
            summary_size = getattr(model, "img_size", None) or getattr(model, "image_size", IMG_SIZE)
            # torchinfo 内部不会自动关梯度，这里用 no_grad 包住：
            with torch.no_grad():
                stats = summary(model=model,
                                input_size=(1, getattr(model, "in_channels", 3),
                                            summary_size, summary_size),  # (batch, 通道, 高, 宽)
                                col_names=["output_size", "num_params", "trainable"],
                                col_width=14,
                                depth=3,
                                row_settings=["var_names"],
                                verbose=0)
            for line in str(stats).splitlines():
                print(line)


    def train_model(model: nn.Module,
                    train_loader: DataLoader,
                    test_loader: DataLoader,
                    optimizer: torch.optim.Optimizer,
                    loss_fn: nn.Module,
                    epochs: int,
                    tag: str) -> dict:
        """训练 + 测试若干个 epoch，返回每轮的指标。

        从零训练和微调共用这一个循环：两者只是模型、优化器和轮数不同。

        参数:
            model: 要训练和评估的模型。
            train_loader: 训练集 DataLoader。
            test_loader: 测试集 DataLoader。
            optimizer: 优化器（只会更新 requires_grad=True 的参数）。
            loss_fn: 损失函数。
            epochs: 训练轮数。
            tag: 打印用的名称（“从零训练”/“微调”）。

        返回:
            包含 train_loss/train_acc/test_loss/test_acc 四个列表的字典。
        """
        results = {"train_loss": [], "train_acc": [],
                   "test_loss": [], "test_acc": []}

        # 防御性设备迁移：模型/损失函数已经在 device 上时几乎零开销；
        # 万一调用方传进来的是 CPU 模型，也能保证前向和损失计算不跨设备
        model.to(device)
        loss_fn.to(device)

        # 样本数在循环外取一次，避免每个 epoch 反复访问 DataLoader.dataset
        num_train_samples = len(train_loader.dataset)
        num_test_samples = len(test_loader.dataset)
        # 下面要用样本数做分母（按真实样本数取平均），空数据集会直接除零，这里提前说清楚
        if num_train_samples == 0 or num_test_samples == 0:
            raise RuntimeError(
                f"数据集为空：训练集 {num_train_samples} 张，测试集 {num_test_samples} 张")

        # 整个流程的起点：同时记录墙钟时间戳（给人看）和高精度计时器（用于算差值）
        training_start_wall = datetime.now()
        training_start_time = time.perf_counter()
        print(f"\n{tag}开始：{training_start_wall:%Y-%m-%d %H:%M:%S}")

        for epoch in range(epochs):
            # 只记录计时起点，时间戳只在整个训练开始/结束时打印
            epoch_start_time = time.perf_counter()

            # ---------- 训练：遍历训练集并更新参数 ----------
            model.train()  # 启用 Dropout
            # 损失用 Python float 累加（loss.item() 反正每批都要做一次 NaN 检查）；
            # 正确数用 0 维张量累加，避免 (pred == y).sum().item() 再触发一次设备同步
            train_loss = 0.0
            train_correct = torch.zeros((), dtype=torch.long, device=device)

            for batch, (X, y) in enumerate(train_loader, start=1):
                # pin_memory=True 时 non_blocking 可让 CPU→GPU 传输与计算重叠
                X = X.to(device, non_blocking=pin_memory)
                y = y.to(device, non_blocking=pin_memory)

                # 前向传播：[BATCH_SIZE, 3, 224, 224] -> [BATCH_SIZE, num_classes]
                logits = model(X)
                loss = loss_fn(logits, y)
                # 每批只做一次设备->CPU 同步（loss.item()），再用 math.isfinite 判断，
                # 避免 torch.isfinite(loss).item() 与 loss.item() 各同步一次
                loss_value = loss.item()
                if not math.isfinite(loss_value):
                    raise FloatingPointError(
                        f"{tag} 第 {epoch + 1} 轮第 {batch} 批损失为 {loss_value}，"
                        "请检查学习率和数据")

                optimizer.zero_grad(set_to_none=True)  # 清空梯度并减少显存占用
                loss.backward()        # 反向传播，计算梯度
                optimizer.step()       # 根据梯度更新参数

                # loss 默认是“批次内均值”，乘回样本数后累加，避免小批次被过度加权
                train_loss += loss_value * len(y)

                # 取分数最大的类别作为预测；先留在设备上累加，整轮结束才同步回 CPU
                train_correct += (logits.argmax(dim=1) == y).sum()

            # 按真实样本数取平均，而不是按批次数取平均
            train_loss /= num_train_samples
            train_acc = train_correct.item() / num_train_samples

            # ---------- 测试：只评估，不更新参数 ----------
            model.eval()  # 关闭 Dropout

            # 测试阶段不需要逐批 NaN 检查，损失和正确数都先在设备上累加，
            # 整轮只同步一次 .item()（GPU 上可省掉每批两次“等设备算完”的开销）
            with torch.inference_mode():  # 不记录梯度，节省内存
                test_loss_t = torch.zeros((), device=device)
                test_correct = torch.zeros((), dtype=torch.long, device=device)
                for X, y in test_loader:
                    X = X.to(device, non_blocking=pin_memory)
                    y = y.to(device, non_blocking=pin_memory)

                    test_logits = model(X)
                    test_loss_t += loss_fn(test_logits, y) * len(y)
                    test_correct += (test_logits.argmax(dim=1) == y).sum()

                test_loss = test_loss_t.item() / num_test_samples
                test_acc = test_correct.item() / num_test_samples

            # 将本轮结果追加到字典中
            results["train_loss"].append(train_loss)
            results["train_acc"].append(train_acc)
            results["test_loss"].append(test_loss)
            results["test_acc"].append(test_acc)

            # 本轮耗时用 perf_counter 计算（不受系统时钟调整影响），随指标一起打印
            epoch_time = time.perf_counter() - epoch_start_time
            print(f"Epoch: {epoch + 1} | train loss: {train_loss:.4f} | train acc: {train_acc:.4f} | "
                  f"test loss: {test_loss:.4f} | test acc: {test_acc:.4f} | "
                  f"epoch time: {epoch_time:.2f}s")

        # perf_counter 不受系统时钟调整（如自动校时）影响，比 time.time() 相减更可靠
        training_time = time.perf_counter() - training_start_time
        print(f"\n{tag}结束：{datetime.now():%Y-%m-%d %H:%M:%S}")
        print(f"[TIME] {tag} 总耗时：{training_time:.2f}s（约 {training_time / 60:.2f} 分钟）")
        if epochs > 0:
            print(f"[TIME] {tag} 平均每轮：{training_time / epochs:.2f}s")

        return results


    def plot_results(results: dict, epochs: int, tag: str) -> None:
        """把每个 epoch 的损失和准确率画成两张曲线图（图标题用英文，避免默认字体缺中文字形）。"""
        # 横坐标为 epoch 编号：1, 2, ..., epochs
        epochs_range = range(1, epochs + 1)
        plt.figure(figsize=(14, 5))

        # 左图：训练集和测试集的损失曲线
        plt.subplot(1, 2, 1)
        plt.plot(epochs_range, results["train_loss"], label="Train loss")
        plt.plot(epochs_range, results["test_loss"], label="Test loss")
        plt.title("Loss over epochs")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()

        # 右图：训练集和测试集的准确率曲线
        plt.subplot(1, 2, 2)
        plt.plot(epochs_range, results["train_acc"], label="Train accuracy")
        plt.plot(epochs_range, results["test_acc"], label="Test accuracy")
        plt.title("Accuracy over epochs")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.legend()

        plt.suptitle(tag)
        plt.tight_layout()
        plt.show()


    def predict_image(model: nn.Module, img_path: Path, transform) -> tuple:
        """对单张图片做推理，返回 (预测类别名, 置信度)。

        参数:
            model: 训练/微调好的模型。
            img_path: 图片路径。
            transform: 与模型配套的预处理（从零训练用 manual_transforms，
                       预训练模型用 PRETRAINED_TRANSFORMS）。
        """
        model.eval()                                     # 关闭 Dropout，进入评估模式
        model.to(device)                                 # 已在该设备上是零开销，防止调用方传了 CPU 模型
        # 统一转成 RGB：灰度图和带透明通道的图片不是 3 通道，直接送进模型会报错；
        # 用 with 确保立即释放文件句柄（Windows 下未关闭的文件会把图片锁住）
        with Image.open(img_path) as image:
            tensor = transform(image.convert("RGB")).unsqueeze(0)  # [3,H,W] -> [1,3,H,W]
        tensor = tensor.to(device)

        with torch.inference_mode():                     # 不记录梯度，省内存
            logits = model(tensor)                       # [1, num_classes]
            probs = torch.softmax(logits, dim=1)         # 原始分数 -> 概率
            confidence, pred_idx = torch.max(probs, dim=1)  # 最大概率值及其类别下标
        return class_names[pred_idx.item()], confidence.item()


    # ==============================================================
    # 第七部分：从头训练 ViT（本地没有预训练权重时先跑的一条路）
    # ==============================================================

    def train_vit_from_scratch() -> nn.Module:
        """在数据集上从头训练 ViT，训练后保存权重并画曲线，返回训练好的模型。"""
        model = ViT(num_classes=len(class_names)).to(device)  # 一次性搬动所有子模块和参数
        report_params(model, "从头训练的 ViT（随机初始化）")

        # 参数分组：bias 和 LayerNorm 的参数不做 weight decay（论文和官方实现的惯例），
        # 其余参数（Linear 权重、CLS 标记、位置编码）正常衰减
        decay_params, no_decay_params = [], []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if param.ndim <= 1 or name.endswith(".bias"):
                no_decay_params.append(param)
            else:
                decay_params.append(param)

        # 论文正文写的是 Adam，但官方实现用的是 AdamW（解耦权重衰减）；
        # beta_1、beta_2 参考论文 4.1 节
        optimizer = torch.optim.AdamW(
            [
                {"params": decay_params, "weight_decay": WEIGHT_DECAY},
                {"params": no_decay_params, "weight_decay": 0.0},
            ],
            lr=LEARNING_RATE,
            betas=(0.9, 0.999),
        )

        results = train_model(model, train_dataloader, test_dataloader,
                              optimizer, loss_fn, EPOCHS, "从零训练ViT")

        # 训练一次要几个小时，把权重存下来，后面才能加载做预测
        torch.save(model.state_dict(), SCRATCH_MODEL_PATH)
        print(f"[INFO] 模型权重已保存：{SCRATCH_MODEL_PATH}")

        # 根据训练结果作图
        plot_results(results, EPOCHS, "From-scratch ViT training")
        return model


    # ==============================================================
    # 第八部分：微调预训练 ViT-B/16（迁移学习）
    # ==============================================================

    def finetune_pretrained_vit() -> nn.Module:
        """加载预训练 ViT-B/16（冻结主干、替换分类头），在数据集上微调分类头。"""
        # 预训练模型是在 ImageNet 的均值和方差下训练的，微调时要用配套的官方变换，
        # 否则输入数值的分布与预训练时不一致，迁移效果会大打折扣；
        # 留出图片同样不参与微调，保证最后的预测是“没见过”的。
        # 这里直接复用第三部分建好的两个 ImageFolder（留出图片已经剔除过了），
        # 只把 transform 属性换成预训练配套的那套：不必把 600 张图片的目录再扫一遍、
        # 也不再做第二遍“类别顺序/留出数量”校验——两套 DataLoader 用的是同一份样本列表。
        # transform 是普通属性，换掉后新建的 DataLoader（含 num_workers>0 的 worker）都用新变换；
        # 旧的 DataLoader 在这之后不会再被迭代，所以不会出现新旧变换混用
        train_data = train_dataloader.dataset
        test_data = test_dataloader.dataset
        train_data.transform = PRETRAINED_TRANSFORMS
        test_data.transform = PRETRAINED_TRANSFORMS
        finetune_dataloader, finetune_test_dataloader = build_dataloaders(
            train_data, test_data, BATCH_SIZE, NUM_WORKERS)

        # 四步曲：获取权重 -> 建模型并载入 -> 冻结主干 -> 换分类头（见 build_pretrained_vit）
        model = build_pretrained_vit(num_classes=len(class_names))
        report_params(model, "预训练 ViT-B/16（主干已冻结，只训练新的分类头）")

        # 只把 requires_grad=True 的参数交给优化器；被冻结的主干自然不会更新。
        # 学习率沿用教程的 1e-3（分类头是随机初始化的，需要比从头训练更大的步长）
        optimizer = torch.optim.Adam(
            [p for p in model.parameters() if p.requires_grad], lr=FINETUNE_LR)

        results = train_model(model, finetune_dataloader, finetune_test_dataloader,
                              optimizer, loss_fn, FINETUNE_EPOCHS, "微调预训练ViT")

        plot_results(results, FINETUNE_EPOCHS, "Fine-tuning ViT-B/16")
        return model




    # ==============================================================
    # 第九部分：用模型预测三张自定义图片
    # ==============================================================
    # 这三张图是第三部分挑出来的留出图片（每类第一张），全程没参与训练和微调，
    # 所以预测结果能比较真实地反映泛化能力，不会出现“模型早就见过这张图”的数据泄漏

    def predict_custom_images(model: nn.Module, transform, tag: str,
                              title: str = "Custom images") -> None:
        """对三张留出图片做预测，打印结果并画图。

        参数:
            model: 要评估的模型（从零训练或微调后的）。
            transform: 与模型配套的预处理。
            tag: 控制台打印用的名称，区分是哪个模型预测的。
            title: 图标题（用英文，避免 matplotlib 默认字体缺中文字形）。
        """
        print(f"\n[INFO] {tag} 对三张自定义图片（全程未参与训练）的预测结果：")
        pred_names = []
        for path, true_name in zip(heldout_paths, heldout_true_names):
            pred_name, confidence = predict_image(model, path, transform)
            pred_names.append(pred_name)
            result = "正确" if pred_name == true_name else "错误"
            print(f"  [{result}] {path.name:<14} 真实类别：{true_name:<6} "
                  f"预测类别：{pred_name:<6} 置信度：{confidence:.2%}")

        # 把图片连同真实/预测标签画出来，预测错误的标题标红；
        # 行列数按图片数量自适应（每行最多 4 张），类别数变化时布局不会崩
        num_images = len(heldout_paths)
        num_cols = min(num_images, 4)
        num_rows = (num_images + num_cols - 1) // num_cols
        plt.figure(figsize=(4 * num_cols, 4 * num_rows))
        for plot_idx, (path, true_name, pred_name) in enumerate(
                zip(heldout_paths, heldout_true_names, pred_names), start=1):
            plt.subplot(num_rows, num_cols, plot_idx)
            # imshow 会立刻把图片转成数组，所以 with 结束后再绘制也没问题
            with Image.open(path) as display_image:
                plt.imshow(display_image.convert("RGB"))
            plt.title(f"true: {true_name}\npred: {pred_name}",
                      color="green" if true_name == pred_name else "red")
            plt.axis("off")
        plt.suptitle(f"{title} (never used in training)")
        plt.tight_layout()
        plt.show()


    # ==============================================================
    # 第十部分：主流程控制
    # ==============================================================
    # 三条路线：
    #   1. 本文件夹里已有预训练权重
    #      → 跳过从头训练，直接微调，然后预测三张自定义图片；
    #   2. 没有预训练权重，但有上次训练保存的 vit_model.pth
    #      → 跳过训练直接加载，预测三张图，再下载预训练权重并微调，再预测三张图；
    #   3. 两者都没有
    #      → 先从零训练、测试并保存模型，预测三张图，
    #        然后下载预训练权重并微调，再预测三张图。
    # 想重新体验完整的“从零训练”路线，把 vit_b_16-c867db91.pth 改名或移走即可。

    if PRETRAINED_WEIGHTS_PATH.is_file():
        # ---------- 路线 1：相当于 goto 到“微调预训练模型”一段 ----------
        print(f"\n[INFO] 检测到预训练权重：{PRETRAINED_WEIGHTS_PATH}")
        print("[INFO] 跳过从头训练流程，直接进入迁移学习（微调）环节。")
        finetuned_vit = finetune_pretrained_vit()
        predict_custom_images(finetuned_vit, PRETRAINED_TRANSFORMS,
                              "微调后的预训练 ViT", "Fine-tuned ViT-B/16")

    else:
        print(f"\n[INFO] 未检测到预训练权重：{PRETRAINED_WEIGHTS_PATH}")
        # 下面"加载已保存模型 / 从头训练"这两条路线整体用三引号字符串注释掉，
        # 只保留"下载预训练权重并微调"这一条路径；要恢复时删掉这对三引号即可
        
        if SCRATCH_MODEL_PATH.is_file():
            # ---------- 路线 2 的前半段：加载上次训练好的模型，跳过训练 ----------
            print(f"[INFO] 检测到上次训练保存的模型：{SCRATCH_MODEL_PATH}，直接加载，跳过训练。")
            vit = ViT(num_classes=len(class_names)).to(device)
            # map_location=device：权重直接落在目标设备上；weights_only=True 只反序列化张量
            vit.load_state_dict(torch.load(SCRATCH_MODEL_PATH, map_location=device,
                                           weights_only=True))
            report_params(vit, "已加载的 ViT（上次从头训练的结果）")
            scratch_tag = "上次训练保存的 ViT（本次直接加载）"
        else:
            # ---------- 路线 3 的前半段：从头训练 ----------
            print("[INFO] 也没有已保存的模型，开始在数据集上从头训练。")
            vit = train_vit_from_scratch()
            scratch_tag = "从头训练的 ViT"

        # 无论“加载”还是“新训练”，都先用这个模型对三张自定义图片做一次预测
        predict_custom_images(vit, manual_transforms, scratch_tag, "From-scratch ViT")
        
        # 接着下载预训练权重并微调
        print("\n[INFO] 接下来下载预训练 ViT-B/16 权重并进行微调。")
        download_pretrained_weights()
        finetuned_vit = finetune_pretrained_vit()
        predict_custom_images(finetuned_vit, PRETRAINED_TRANSFORMS,
                              "微调后的预训练 ViT", "Fine-tuned ViT-B/16")


    