import os
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import albumentations as A
from albumentations.pytorch import ToTensorV2
import matplotlib.pyplot as plt
from tqdm import tqdm
import warnings

warnings.filterwarnings('ignore')

# ====================== 配置参数 ======================
# 路径配置
TRAIN_IMAGE_DIR = "./train/image"
TRAIN_LABEL_DIR = "./train/label"
TEST_IMAGE_DIR = "./test/image"
OUTPUT_DIR = "./test/prediction"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 训练参数
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGE_SIZE = (256, 256)  # 统一图像尺寸
BATCH_SIZE = 4  # 小批次适应小数据集
EPOCHS = 100
LEARNING_RATE = 1e-4
PATIENCE = 15  # 早停耐心值
WEIGHT_DECAY = 1e-5  # 权重衰减防止过拟合

# ====================== 数据预处理与增强 ======================
# 训练集增强（针对小数据集）
train_transform = A.Compose([
    A.Resize(height=IMAGE_SIZE[0], width=IMAGE_SIZE[1]),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomRotate90(p=0.5),
    A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=15, p=0.5),
    A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.5),
    A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
    A.Normalize(mean=[0.5], std=[0.5]),  # 单通道归一化
    ToTensorV2()
])

# 测试集仅做标准化和尺寸调整
test_transform = A.Compose([
    A.Resize(height=IMAGE_SIZE[0], width=IMAGE_SIZE[1]),
    A.Normalize(mean=[0.5], std=[0.5]),
    ToTensorV2()
])


# ====================== 数据集定义 ======================
class VesselDataset(Dataset):
    def __init__(self, image_dir, label_dir=None, transform=None, is_test=False):
        self.image_dir = image_dir
        self.label_dir = label_dir
        self.transform = transform
        self.is_test = is_test
        self.image_names = sorted([f for f in os.listdir(image_dir) if f.endswith(('.png', '.jpg', '.jpeg'))])

    def __len__(self):
        return len(self.image_names)

    def __getitem__(self, idx):
        # 读取图像
        img_path = os.path.join(self.image_dir, self.image_names[idx])
        image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)  # 血管图像多为灰度图
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)  # 转为3通道适配增强

        if self.is_test:
            if self.transform:
                augmented = self.transform(image=image)
                image = augmented['image']
            return image, self.image_names[idx]

        # 读取标签
        label_path = os.path.join(self.label_dir, self.image_names[idx])
        label = cv2.imread(label_path, cv2.IMREAD_GRAYSCALE)
        # 标签二值化（确保只有0和1）
        label = (label > 127).astype(np.uint8)

        # 数据增强
        if self.transform:
            augmented = self.transform(image=image, mask=label)
            image = augmented['image']
            label = augmented['mask']

        # 调整维度：(C, H, W)
        image = image[0:1, :, :]  # 转回单通道
        label = label.unsqueeze(0).float()

        return image, label


# ====================== U-Net模型定义 ======================
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        # 处理尺寸不匹配
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = nn.functional.pad(x1, [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):
    def __init__(self, n_channels=1, n_classes=1):
        super(UNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes

        self.inc = DoubleConv(n_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        self.down4 = Down(512, 1024)
        self.up1 = Up(1024, 512)
        self.up2 = Up(512, 256)
        self.up3 = Up(256, 128)
        self.up4 = Up(128, 64)
        self.outc = OutConv(64, n_classes)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.outc(x)
        return torch.sigmoid(logits)  # 二分类用sigmoid


# ====================== 损失函数（针对小数据集优化） ======================
class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        pred = pred.contiguous().view(-1)
        target = target.contiguous().view(-1)
        intersection = (pred * target).sum()
        dice = (2. * intersection + self.smooth) / (pred.sum() + target.sum() + self.smooth)
        return 1 - dice


# 组合损失：交叉熵+Dice（平衡类别不平衡）
class CombinedLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.bce = nn.BCELoss()
        self.dice = DiceLoss()

    def forward(self, pred, target):
        return 0.5 * self.bce(pred, target) + 0.5 * self.dice(pred, target)


# ====================== 训练函数 ======================
def train_model(model, train_loader, criterion, optimizer, scheduler, num_epochs, device):
    model.train()
    best_loss = float('inf')
    patience_counter = 0

    for epoch in range(num_epochs):
        running_loss = 0.0
        pbar = tqdm(train_loader, desc=f'Epoch {epoch + 1}/{num_epochs}')

        for images, labels in pbar:
            images = images.to(device)
            labels = labels.to(device)

            # 前向传播
            outputs = model(images)
            loss = criterion(outputs, labels)

            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            pbar.set_postfix({'loss': loss.item()})

        epoch_loss = running_loss / len(train_loader.dataset)
        scheduler.step(epoch_loss)  # 基于损失调整学习率

        # 早停机制
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            patience_counter = 0
            torch.save(model.state_dict(), 'best_vessel_unet.pth')
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f'早停触发，最佳损失: {best_loss:.4f}')
                break

        print(f'Epoch {epoch + 1} 平均损失: {epoch_loss:.4f}, 最佳损失: {best_loss:.4f}')

    # 加载最佳模型
    model.load_state_dict(torch.load('best_vessel_unet.pth'))
    return model


# ====================== 预测函数 ======================
def predict(model, test_loader, output_dir, device):
    model.eval()
    os.makedirs(output_dir, exist_ok=True)

    with torch.no_grad():
        for images, img_names in tqdm(test_loader, desc='预测中'):
            images = images.to(device)
            outputs = model(images)

            # 阈值处理得到二值分割结果
            preds = (outputs > 0.5).cpu().numpy().astype(np.uint8)

            for pred, img_name in zip(preds, img_names):
                # 恢复原始尺寸（如果需要）
                pred = pred.squeeze(0) * 255  # 转为0-255
                # 保存结果
                cv2.imwrite(os.path.join(output_dir, img_name), pred)


# ====================== 主流程 ======================
if __name__ == "__main__":
    # 1. 创建数据集和数据加载器
    train_dataset = VesselDataset(
        image_dir=TRAIN_IMAGE_DIR,
        label_dir=TRAIN_LABEL_DIR,
        transform=train_transform
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0 if os.name == 'nt' else 4  # Windows下num_workers设为0
    )

    test_dataset = VesselDataset(
        image_dir=TEST_IMAGE_DIR,
        transform=test_transform,
        is_test=True
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0 if os.name == 'nt' else 4
    )

    # 2. 初始化模型、损失函数、优化器
    model = UNet(n_channels=1, n_classes=1).to(DEVICE)
    criterion = CombinedLoss()  # 组合损失更适合小数据集和分割任务
    optimizer = optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY  # 权重衰减防止过拟合
    )
    # 学习率调度器：损失不下降时降低学习率
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=5,
        verbose=True
    )

    # 3. 训练模型
    print(f'开始训练，使用设备: {DEVICE}')
    model = train_model(model, train_loader, criterion, optimizer, scheduler, EPOCHS, DEVICE)

    # 4. 测试集预测
    print('开始预测测试集')
    predict(model, test_loader, OUTPUT_DIR, DEVICE)

    print(f'训练完成！最佳模型保存为 best_vessel_unet.pth')
    print(f'测试集分割结果已保存至: {OUTPUT_DIR}')