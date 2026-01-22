import os
import csv
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms, models
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np
from PIL import Image
import random
from tqdm import tqdm


# 固定随机种子以保证可复现性
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(42)

# ===================== 配置参数 =====================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_ROOT = "./fer_data"  # 数据集根目录
NUM_CLASSES = 6  # 6类表情：Angry(0),Fear(1),Happy(2),Neutral(3),Sad(4),Surprise(5)
EPOCHS = 300
BATCH_SIZE = 128
LEARNING_RATE = 0.1
MOMENTUM = 0.9
WEIGHT_DECAY = 1e-4
T_MAX = EPOCHS  # 余弦退火周期
IMAGE_SIZE = 64  # 图像尺寸
# 类别映射（用于最终预测）
EMOTION_MAP = {
    "Angry": 0,
    "Fear": 1,
    "Happy": 2,
    "Neutral": 3,
    "Sad": 4,
    "Surprise": 5
}
# 反向映射（用于验证）
IDX_TO_EMOTION = {v: k for k, v in EMOTION_MAP.items()}


# ===================== 核心组件实现 =====================
# Label Smooth交叉熵损失
class LabelSmoothCrossEntropy(nn.Module):
    def __init__(self, smoothing=0.1, num_classes=6):
        super().__init__()
        self.smoothing = smoothing
        self.num_classes = num_classes

    def forward(self, pred, target):
        pred = pred.log_softmax(dim=-1)
        with torch.no_grad():
            true_dist = torch.zeros_like(pred)
            true_dist.fill_(self.smoothing / (self.num_classes - 1))
            true_dist.scatter_(1, target.unsqueeze(1), 1.0 - self.smoothing)
        return torch.mean(torch.sum(-true_dist * pred, dim=-1))


# Mixup数据增强
def mixup_data(x, y, alpha=1.0):
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1

    batch_size = x.size()[0]
    index = torch.randperm(batch_size).to(DEVICE)

    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


# FiveCrop处理（训练/测试均使用）
class FiveCropTransform:
    def __init__(self, size, is_train=True):
        self.size = size
        self.is_train = is_train
        self.five_crop = transforms.FiveCrop(size)

        # 训练集的FiveCrop后增强
        self.train_transform = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1), shear=10),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            transforms.RandomErasing(p=0.5, scale=(0.02, 0.2), ratio=(0.3, 3.3), value=0)
        ])

        # 测试集的FiveCrop后变换
        self.test_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def __call__(self, img):
        # 先resize再FiveCrop
        img = transforms.Resize((self.size + 8, self.size + 8))(img)  # 预留裁剪空间
        crops = self.five_crop(img)  # 生成5个crop

        # 训练集：每个crop单独做数据增强
        if self.is_train:
            return torch.stack([self.train_transform(crop) for crop in crops])
        # 测试集：仅标准化
        else:
            return torch.stack([self.test_transform(crop) for crop in crops])


# 自定义训练数据集（处理FiveCrop的维度）
class TrainEmotionDataset(datasets.ImageFolder):
    def __getitem__(self, index):
        path, target = self.samples[index]
        img = self.loader(path)

        if self.transform is not None:
            img = self.transform(img)  # [5, 3, 64, 64]

        # 训练时随机选一个crop，增加随机性
        crop_idx = random.randint(0, 4)
        img = img[crop_idx]  # [3, 64, 64]

        return img, target


# 自定义测试数据集（仅用于加载图片，无类别标签）
class TestEmotionDataset(Dataset):
    def __init__(self, root, transform=None):
        self.root = root
        self.transform = transform
        self.image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.gif')
        self.image_paths = [
            os.path.join(root, f) for f in os.listdir(root)
            if f.lower().endswith(self.image_extensions)
        ]
        self.image_names = [
            f for f in os.listdir(root)
            if f.lower().endswith(self.image_extensions)
        ]

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        img_path = self.image_paths[index]
        img_name = self.image_names[index]
        img = Image.open(img_path).convert('RGB')

        if self.transform is not None:
            img = self.transform(img)  # [5, 3, 64, 64]

        return img, img_name


# ===================== 数据预处理 =====================
# 训练集变换（含FiveCrop+所有数据增强）
train_transform = FiveCropTransform(size=IMAGE_SIZE, is_train=True)
# 测试集变换（含FiveCrop，用于验证/预测）
test_transform = FiveCropTransform(size=IMAGE_SIZE, is_train=False)

# ===================== 数据集加载 =====================
# 加载训练集（使用自定义数据集处理FiveCrop）
train_dataset = TrainEmotionDataset(
    root=os.path.join(DATA_ROOT, "train"),
    transform=train_transform
)

# 加载测试集（仅加载图片，无类别标签）
test_dataset = TestEmotionDataset(
    root=os.path.join(DATA_ROOT, "test"),
    transform=test_transform
)

# 创建数据加载器
train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=4 if os.cpu_count() > 4 else os.cpu_count(),
    pin_memory=True,
    drop_last=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=4 if os.cpu_count() > 4 else os.cpu_count(),
    pin_memory=True
)


# ===================== 模型构建 =====================
def build_model():
    # 加载预训练ResNet18
    model = models.resnet18(pretrained=True)
    # 修改最后一层全连接层适配6类分类
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, NUM_CLASSES)
    # 移至设备
    model = model.to(DEVICE)
    return model


# ===================== 训练函数 =====================
def train_one_epoch(model, train_loader, criterion, optimizer, epoch):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    pbar = tqdm(train_loader, desc=f"Epoch [{epoch + 1}/{EPOCHS}]")
    for batch_idx, (data, target) in enumerate(pbar):
        data, target = data.to(DEVICE), target.to(DEVICE)  # data: [B, 3, 64, 64]

        # Mixup增强
        data, targets_a, targets_b, lam = mixup_data(data, target, alpha=1.0)

        # 前向传播
        optimizer.zero_grad()
        output = model(data)
        loss = mixup_criterion(criterion, output, targets_a, targets_b, lam)

        # 反向传播
        loss.backward()
        optimizer.step()

        # 计算指标
        total_loss += loss.item() * data.size(0)
        _, pred = torch.max(output, 1)
        total_correct += (lam * pred.eq(targets_a.data).sum() + (1 - lam) * pred.eq(targets_b.data).sum()).item()
        total_samples += data.size(0)

        # 更新进度条
        pbar.set_postfix({
            "Loss": f"{loss.item():.4f}",
            "Acc": f"{total_correct / total_samples:.4f}",
            "LR": f"{optimizer.param_groups[0]['lr']:.6f}"
        })

    epoch_loss = total_loss / total_samples
    epoch_acc = total_correct / total_samples
    return epoch_loss, epoch_acc


# ===================== 预测并生成CSV =====================
def predict_and_generate_csv(model, test_loader, csv_path):
    """
    对测试集图片预测并生成CSV
    :param model: 训练好的模型
    :param test_loader: 测试集数据加载器
    :param csv_path: 输出CSV路径
    """
    model.eval()
    results = []

    with torch.no_grad():
        for data, img_names in tqdm(test_loader, desc="Predicting test images"):
            # data形状：[B, 5, 3, 64, 64]
            batch_size, ncrops, c, h, w = data.size()
            data = data.view(-1, c, h, w).to(DEVICE)  # 展平为[B*5, 3, 64, 64]

            output = model(data)
            output = output.view(batch_size, ncrops, -1).mean(1)  # 5个crop预测结果平均
            _, pred_idx = torch.max(output, 1)

            # 保存每个图片的预测结果
            for img_name, pred in zip(img_names, pred_idx.cpu().numpy()):
                results.append([img_name, int(pred)])

    # 写入CSV
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['ID', 'Emotion'])  # 表头
        writer.writerows(results)

    print(f"预测结果已保存至: {csv_path}")


# ===================== 主训练流程 =====================
def main():
    # 构建模型
    model = build_model()

    # 定义损失函数、优化器、调度器
    criterion = LabelSmoothCrossEntropy(smoothing=0.1, num_classes=NUM_CLASSES)
    optimizer = optim.SGD(
        model.parameters(),
        lr=LEARNING_RATE,
        momentum=MOMENTUM,
        weight_decay=WEIGHT_DECAY
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=T_MAX, eta_min=1e-5)

    # 训练记录
    best_train_acc = 0.0

    print("=" * 50)
    print(f"开始训练 ResNet18 情感分类模型（训练+测试均使用FiveCrop）")
    print(f"设备: {DEVICE}")
    print(f"类别数: {NUM_CLASSES}")
    print(f"训练轮数: {EPOCHS}")
    print(f"批次大小: {BATCH_SIZE}")
    print(f"图像尺寸: {IMAGE_SIZE}x{IMAGE_SIZE}")
    print("=" * 50)

    # 训练循环
    for epoch in range(EPOCHS):
        # 训练
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, epoch)

        # 学习率调度
        scheduler.step()

        # 保存最佳模型（基于训练准确率）
        if train_acc > best_train_acc:
            best_train_acc = train_acc
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_acc': best_train_acc,
                'class_map': EMOTION_MAP
            }, 'best_emotion_model.pth')
            print(f"✅ 最佳模型更新! 训练准确率: {best_train_acc:.4f}")

        # 打印epoch总结
        print(f"\nEpoch [{epoch + 1}/{EPOCHS}] Summary:")
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"Best Train Acc: {best_train_acc:.4f}")
        print(f"Current LR: {optimizer.param_groups[0]['lr']:.6f}\n")

    # 保存最终模型
    torch.save(model.state_dict(), 'final_emotion_model.pth')
    print(f"训练完成! 最终最佳训练准确率: {best_train_acc:.4f}")

    # 加载最佳模型进行预测
    print("\n开始对测试集图片进行预测...")
    best_model = build_model()
    checkpoint = torch.load('best_emotion_model.pth', map_location=DEVICE)
    best_model.load_state_dict(checkpoint['model_state_dict'])

    # 生成预测CSV
    predict_and_generate_csv(
        model=best_model,
        test_loader=test_loader,
        csv_path="emotion_prediction.csv"
    )


if __name__ == "__main__":
    main()