import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from transformers import ViTModel, ViTImageProcessor
import numpy as np
import pandas as pd
from tqdm import tqdm
from PIL import Image
import warnings

warnings.filterwarnings('ignore')

# ===================== 1. 设备配置 =====================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")


# ===================== 2. 自定义数据集类 =====================
class FoldDataset(Dataset):
    def __init__(self, data_dir, transform=None):
        self.data_dir = data_dir
        self.transform = transform
        self.image_paths = []
        self.labels = []

        self.classes = sorted([d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))])
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        assert len(self.classes) == 5, "数据集必须包含5个类别"

        for cls_name in self.classes:
            cls_dir = os.path.join(data_dir, cls_name)
            for img_name in os.listdir(cls_dir):
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                    self.image_paths.append(os.path.join(cls_dir, img_name))
                    self.labels.append(self.class_to_idx[cls_name])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        label = self.labels[idx]

        if self.transform:
            image = self.transform(image)

        return image, label


# ===================== 3. 模型融合架构（核心修复） =====================
class ViTDenseNetFusion(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()

        # -------- ViT 配置（本地路径） --------
        VIT_LOCAL_PATH = r".\vit-base-patch16-224"  # 替换为你的ViT本地路径
        assert os.path.exists(VIT_LOCAL_PATH), f"ViT本地路径不存在: {VIT_LOCAL_PATH}"

        # -------- ViT特征提取（禁用处理器的所有预处理） --------
        self.vit_processor = ViTImageProcessor.from_pretrained(
            VIT_LOCAL_PATH,
            local_files_only=True,
            do_rescale=False,
            do_normalize=False,
            do_resize=False  # 关键：禁用ViT处理器的resize（已在transform中完成）
        )
        self.vit = ViTModel.from_pretrained(VIT_LOCAL_PATH, local_files_only=True)
        for param in self.vit.parameters():
            param.requires_grad = False
        self.vit_dim = self.vit.config.hidden_size  # ViT CLS token维度：768

        # -------- DenseNet特征提取（修复权重键名+维度适配） --------
        self.densenet = models.densenet121(pretrained=False)
        DENSENET_WEIGHT_PATH = r".\densenet121-a639ec97.pth"  # 替换为你的DenseNet权重路径
        assert os.path.exists(DENSENET_WEIGHT_PATH), f"DenseNet权重文件不存在: {DENSENET_WEIGHT_PATH}"

        # 修复权重键名不匹配问题
        state_dict = torch.load(DENSENET_WEIGHT_PATH, map_location=device)
        new_state_dict = {}
        for k, v in state_dict.items():
            new_k = k.replace('.1', '1').replace('.2', '2')  # 替换.1/.2为1/2
            new_state_dict[new_k] = v
        self.densenet.load_state_dict(new_state_dict, strict=False)

        # 移除DenseNet的分类头，保留特征提取部分
        self.densenet_features = nn.Sequential(*list(self.densenet.children())[:-1])
        # 添加全局平均池化，将[1024,7,7]转为[1024]
        self.densenet_pool = nn.AdaptiveAvgPool2d((1, 1))
        for param in self.densenet_features.parameters():
            param.requires_grad = False
        self.densenet_dim = 1024  # DenseNet121最终特征维度：1024

        # -------- 特征融合 + MLP分类器 --------
        self.fusion_dim = self.vit_dim + self.densenet_dim  # 768+1024=1792
        self.mlp = nn.Sequential(
            nn.Linear(self.fusion_dim, 1024),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        # -------- ViT特征提取 --------
        # 直接构造ViT输入（跳过处理器的PIL转换）
        vit_inputs = {
            "pixel_values": x.to(device)
        }
        vit_outputs = self.vit(**vit_inputs)
        vit_feat = vit_outputs.last_hidden_state[:, 0, :]  # [batch, 768]

        # -------- DenseNet特征提取（修复维度） --------
        densenet_feat = self.densenet_features(x)  # [batch, 1024, 7, 7]
        densenet_feat = self.densenet_pool(densenet_feat)  # [batch, 1024, 1, 1]
        densenet_feat = torch.flatten(densenet_feat, 1)  # [batch, 1024]

        # -------- 特征融合 + 分类 --------
        fusion_feat = torch.cat([vit_feat, densenet_feat], dim=1)  # [batch, 1792]
        output = self.mlp(fusion_feat)  # [batch, 5]

        return output


# ===================== 4. 训练函数 =====================
def train_single_fold(fold_idx, train_dir, val_dir, transform, batch_size=32, lr=5e-5, epochs=100):
    # 构建数据集
    train_dataset = FoldDataset(train_dir, transform)
    val_dataset = FoldDataset(val_dir, transform)

    # DataLoader（Windows下num_workers=0避免多进程报错）
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=0, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=0, pin_memory=True
    )

    # 初始化模型/损失/优化器
    model = ViTDenseNetFusion(num_classes=5).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr)

    # 训练记录
    best_val_acc = 0.0
    best_model_state = None
    train_log = {
        'epoch': [], 'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': []
    }

    for epoch in range(epochs):
        # 训练阶段
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0
        pbar = tqdm(train_loader, desc=f'Fold {fold_idx} Epoch {epoch + 1}/{epochs} [Train]')

        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)

            # 前向传播
            outputs = model(images)
            loss = criterion(outputs, labels)

            # 反向传播 + 优化
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # 统计指标
            train_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            train_total += labels.size(0)
            train_correct += (preds == labels).sum().item()

            # 进度条更新
            pbar.set_postfix({
                'loss': train_loss / train_total,
                'acc': train_correct / train_total
            })

        # 验证阶段
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            pbar = tqdm(val_loader, desc=f'Fold {fold_idx} Epoch {epoch + 1}/{epochs} [Val]')
            for images, labels in pbar:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * images.size(0)
                _, preds = torch.max(outputs, 1)
                val_total += labels.size(0)
                val_correct += (preds == labels).sum().item()

                pbar.set_postfix({
                    'loss': val_loss / val_total,
                    'acc': val_correct / val_total
                })

        # 计算平均指标
        avg_train_loss = train_loss / train_total
        avg_train_acc = train_correct / train_total
        avg_val_loss = val_loss / val_total
        avg_val_acc = val_correct / val_total

        # 记录日志
        train_log['epoch'].append(epoch + 1)
        train_log['train_loss'].append(avg_train_loss)
        train_log['train_acc'].append(avg_train_acc)
        train_log['val_loss'].append(avg_val_loss)
        train_log['val_acc'].append(avg_val_acc)

        # 保存最佳模型
        if avg_val_acc > best_val_acc:
            best_val_acc = avg_val_acc
            best_model_state = model.state_dict().copy()
            os.makedirs('best_models', exist_ok=True)
            torch.save(best_model_state, f'best_models/fold_{fold_idx}_best.pth')

        # 打印日志
        print(f'Fold {fold_idx} Epoch {epoch + 1} | '
              f'Train Loss: {avg_train_loss:.4f}, Train Acc: {avg_train_acc:.4f} | '
              f'Val Loss: {avg_val_loss:.4f}, Val Acc: {avg_val_acc:.4f} | '
              f'Best Val Acc: {best_val_acc:.4f}')

    # 转换日志为DataFrame
    log_df = pd.DataFrame(train_log)

    # 返回训练结果
    return {
        'fold_idx': fold_idx,
        'train_dir': train_dir,
        'best_val_acc': best_val_acc,
        'best_model_state': best_model_state,
        'best_model_path': f'best_models/fold_{fold_idx}_best.pth',
        'train_log': log_df
    }


# ===================== 5. 主流程 =====================
def main():
    # 核心参数
    ROOT_DATA_DIR = r"C:\Users\16119\Desktop\dataset"  # 替换为你的数据集根目录
    BATCH_SIZE = 32
    LEARNING_RATE = 5e-5
    EPOCHS = 100

    # -------- 图像预处理（统一归一化，适配ViT和DenseNet） --------
    transform = transforms.Compose([
        transforms.Resize((224, 224)),  # 统一尺寸
        transforms.ToTensor(),  # 转为[0,1]的tensor
        # 使用ViT默认的归一化参数（与DenseNet兼容）
        transforms.Normalize(
            mean=[0.5, 0.5, 0.5],  # ViT默认均值
            std=[0.5, 0.5, 0.5]  # ViT默认标准差
        )
    ])

    # 初始化保存变量
    train_dirs = {}
    fold_results = {}

    # 遍历5折训练
    for fold_idx in range(1, 6):
        print(f"\n===================== 开始训练 Fold {fold_idx} =====================")
        train_dir = os.path.join(ROOT_DATA_DIR, f'fold_{fold_idx}', 'train')
        val_dir = os.path.join(ROOT_DATA_DIR, f'fold_{fold_idx}', 'test')

        # 检查路径有效性
        assert os.path.exists(train_dir), f"训练集路径不存在: {train_dir}"
        assert os.path.exists(val_dir), f"验证集路径不存在: {val_dir}"

        # 保存训练集地址
        train_dirs[f'fold_{fold_idx}'] = train_dir

        # 训练当前折
        fold_result = train_single_fold(
            fold_idx=fold_idx,
            train_dir=train_dir,
            val_dir=val_dir,
            transform=transform,
            batch_size=BATCH_SIZE,
            lr=LEARNING_RATE,
            epochs=EPOCHS
        )

        # 保存当前折结果
        fold_results[f'fold_{fold_idx}'] = fold_result

    # 保存所有结果
    # 1. 训练集地址
    pd.DataFrame(list(train_dirs.items()), columns=['fold', 'train_dir']).to_csv('train_dirs.csv', index=False)

    # 2. 结果摘要
    summary_data = []
    for fold, res in fold_results.items():
        summary_data.append({
            'fold': fold,
            'train_dir': res['train_dir'],
            'best_val_acc': res['best_val_acc'],
            'best_model_path': res['best_model_path']
        })
    pd.DataFrame(summary_data).to_csv('fold_results_summary.csv', index=False)

    # 3. 详细日志
    os.makedirs('fold_logs', exist_ok=True)
    for fold, res in fold_results.items():
        res['train_log'].to_csv(f'fold_logs/{fold}_log.csv', index=False)

    print("\n===================== 所有折训练完成 =====================")
    print(f"训练集地址保存至: train_dirs.csv")
    print(f"结果摘要保存至: fold_results_summary.csv")
    print(f"详细日志保存至: fold_logs/")
    print(f"最佳模型保存至: best_models/")

    return train_dirs, fold_results


# ===================== 6. 执行训练 =====================
if __name__ == '__main__':
    train_dirs, fold_results = main()

    # 打印各折最佳准确率
    print("\n各折最佳验证准确率:")
    for fold, res in fold_results.items():
        print(f"{fold}: {res['best_val_acc']:.4f}")