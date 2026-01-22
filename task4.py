import os
import cv2
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm
from sklearn.model_selection import train_test_split
import torchvision.models as models

# ====================== 全局参数配置 ======================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGE_SIZE = (512, 512)  # 统一图像尺寸
BATCH_SIZE = 8  # GPU内存不足可改为4/2
EPOCHS = 50
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-5
# 损失权重：平衡检测和回归任务
DETECTION_LOSS_WEIGHT = 1.0
REGRESSION_LOSS_WEIGHT = 0.5

# 数据路径（请根据你的实际路径修改）
TRAIN_IMG_DIR = "data/train"
TEST_IMG_DIR = "data/test"
TRAIN_LOCATION_PATH = "data/train_location.csv"
FOVEA_GT_PATH = "data/fovea_localization_train_GT.csv"

# ====================== 数据集类 ======================
class FoveaDataset(Dataset):
    def __init__(self, img_dir, location_df, fovea_df, transform=None, is_train=True):
        self.img_dir = img_dir
        self.transform = transform
        self.is_train = is_train
        
        # 合并黄斑检测框和中心凹坐标标注
        self.df = pd.merge(location_df, fovea_df, on="data", how="inner")
        # 标记中心凹是否可见（坐标为(0,0)则不可见）
        self.df["is_visible"] = ~((self.df["Fovea_X"] == 0) & (self.df["Fovea_Y"] == 0))
        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        # 1. 读取图像
        img_name = self.df.iloc[idx]["data"]
        img_path = os.path.join(self.img_dir, img_name)
        image = cv2.imread(img_path)
        if image is None:
            raise ValueError(f"无法读取图像: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w = image.shape[:2]
        
        # 2. 获取标注（黄斑框 + 中心凹坐标）
        x1, y1, x2, y2 = self.df.iloc[idx][["x1", "y1", "x2", "y2"]]
        fovea_x, fovea_y = self.df.iloc[idx][["Fovea_X", "Fovea_Y"]]
        is_visible = self.df.iloc[idx]["is_visible"]
        
        # 3. 数据增强/预处理
        if self.transform:
            transformed = self.transform(
                image=image,
                bboxes=[[x1, y1, x2, y2]],
                class_labels=[0]  # 黄斑仅1个类别
            )
            image = transformed["image"]
            # 更新变换后的黄斑框坐标
            x1, y1, x2, y2 = transformed["bboxes"][0] if len(transformed["bboxes"]) > 0 else (0,0,0,0)
        
        # 4. 坐标归一化（转[0,1]范围，方便模型训练）
        detection_label = torch.tensor([
            x1/IMAGE_SIZE[0], y1/IMAGE_SIZE[1],
            x2/IMAGE_SIZE[0], y2/IMAGE_SIZE[1]
        ], dtype=torch.float32)
        
        # 中心凹坐标基于原始图像尺寸归一化（不可见则为0）
        fovea_x_norm = fovea_x/w if is_visible else 0.0
        fovea_y_norm = fovea_y/h if is_visible else 0.0
        regression_label = torch.tensor([fovea_x_norm, fovea_y_norm, float(is_visible)], dtype=torch.float32)
        
        return {
            "image": image,
            "detection_label": detection_label,  # 黄斑框归一化坐标
            "regression_label": regression_label, # 中心凹坐标+可见标记
            "original_size": (w, h),
            "img_name": img_name
        }

# ====================== 数据变换 ======================
def get_transforms(is_train=True):
    if is_train:
        # 训练集：数据增强
        transform = A.Compose([
            A.Resize(height=IMAGE_SIZE[1], width=IMAGE_SIZE[0]),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.2),
            A.RandomRotate90(p=0.2),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ], bbox_params=A.BboxParams(format="pascal_voc", label_fields=["class_labels"]))
    else:
        # 验证集：仅Resize+归一化
        transform = A.Compose([
            A.Resize(height=IMAGE_SIZE[1], width=IMAGE_SIZE[0]),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ], bbox_params=A.BboxParams(format="pascal_voc", label_fields=["class_labels"]))
    return transform

# ====================== 模型构建（双分支：检测+回归） ======================
class FoveaModel(nn.Module):
    def __init__(self):
        super(FoveaModel, self).__init__()
        # 骨干网络：ResNet50预训练，提取图像特征
        self.backbone = models.resnet50(pretrained=True)
        self.backbone = nn.Sequential(*list(self.backbone.children())[:-1])  # 移除最后一层全连接
        
        # 冻结骨干网络前几层（减少计算量，防止过拟合）
        for param in list(self.backbone.parameters())[:-10]:
            param.requires_grad = False
        
        # 分支1：黄斑检测（输出4维：x1,y1,x2,y2）
        self.detection_branch = nn.Sequential(
            nn.Linear(2048, 1024),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 4)
        )
        
        # 分支2：中心凹坐标回归（融合检测特征，输出2维：x,y）
        self.regression_branch = nn.Sequential(
            nn.Linear(2048 + 4, 1024),  # 融合骨干特征+检测结果
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 2)
        )
        
        self.sigmoid = nn.Sigmoid()  # 确保输出在[0,1]
    
    def forward(self, x):
        # 1. 骨干网络提取特征
        features = self.backbone(x)
        features = features.view(features.size(0), -1)  # 展平：[batch, 2048]
        
        # 2. 黄斑检测分支
        detection_out = self.detection_branch(features)
        detection_out = self.sigmoid(detection_out)  # 归一化到[0,1]
        
        # 3. 融合特征+中心凹回归
        fused_features = torch.cat([features, detection_out], dim=1)
        regression_out = self.regression_branch(fused_features)
        regression_out = self.sigmoid(regression_out)
        
        return detection_out, regression_out

# ====================== 损失函数 ======================
class CIoULoss(nn.Module):
    """CIoU损失：比IoU更鲁棒的边界框损失"""
    def forward(self, pred, target):
        # 反归一化到图像尺寸
        pred = pred * IMAGE_SIZE[0]
        target = target * IMAGE_SIZE[0]
        
        # 计算交集/并集
        pred_x1, pred_y1, pred_x2, pred_y2 = pred[:,0], pred[:,1], pred[:,2], pred[:,3]
        target_x1, target_y1, target_x2, target_y2 = target[:,0], target[:,1], target[:,2], target[:,3]
        
        inter_x1 = torch.max(pred_x1, target_x1)
        inter_y1 = torch.max(pred_y1, target_y1)
        inter_x2 = torch.min(pred_x2, target_x2)
        inter_y2 = torch.min(pred_y2, target_y2)
        inter_area = torch.clamp(inter_x2 - inter_x1, min=0) * torch.clamp(inter_y2 - inter_y1, min=0)
        
        pred_area = (pred_x2 - pred_x1) * (pred_y2 - pred_y1)
        target_area = (target_x2 - target_x1) * (target_y2 - target_y1)
        union_area = pred_area + target_area - inter_area
        
        # IoU + 中心距离 + 长宽比惩罚
        iou = inter_area / (union_area + 1e-6)
        center_dist = ((pred_x1+pred_x2)/2 - (target_x1+target_x2)/2)**2 + ((pred_y1+pred_y2)/2 - (target_y1+target_y2)/2)**2
        enclose_diag = (torch.max(pred_x2, target_x2) - torch.min(pred_x1, target_x1))**2 + (torch.max(pred_y2, target_y2) - torch.min(pred_y1, target_y1))**2
        ciou = iou - (center_dist/(enclose_diag+1e-6))
        
        # 长宽比一致性
        v = (4/np.pi**2) * torch.pow(torch.atan((target_x2-target_x1)/(target_y2-target_y1+1e-6)) - torch.atan((pred_x2-pred_x1)/(pred_y2-pred_y1+1e-6)), 2)
        alpha = v / (1 - iou + v + 1e-6)
        ciou = ciou - alpha * v
        
        return (1 - ciou).mean()

def total_loss(pred_detection, pred_regression, target_detection, target_regression):
    """总损失：检测损失 + 回归损失（仅可见样本）"""
    # 1. 黄斑检测损失
    ciou_loss = CIoULoss()
    detection_loss = ciou_loss(pred_detection, target_detection)
    
    # 2. 中心凹回归损失（仅计算可见样本）
    is_visible = target_regression[:, 2]
    regression_loss = 0.0
    if torch.sum(is_visible) > 0:
        pred_visible = pred_regression[is_visible == 1.0]
        target_visible = target_regression[is_visible == 1.0][:, :2]
        regression_loss = nn.MSELoss()(pred_visible, target_visible)
    
    # 3. 加权总损失
    total = DETECTION_LOSS_WEIGHT * detection_loss + REGRESSION_LOSS_WEIGHT * regression_loss
    return total, detection_loss, regression_loss

# ====================== 训练函数 ======================
def train_model(model, train_loader, val_loader, optimizer, epochs, device):
    best_val_loss = float('inf')
    for epoch in range(epochs):
        # 训练阶段
        model.train()
        train_total_loss, train_det_loss, train_reg_loss = 0.0, 0.0, 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]")
        for batch in pbar:
            # 加载数据到设备
            images = batch["image"].to(device)
            target_det = batch["detection_label"].to(device)
            target_reg = batch["regression_label"].to(device)
            
            # 前向传播
            pred_det, pred_reg = model(images)
            loss, det_loss, reg_loss = total_loss(pred_det, pred_reg, target_det, target_reg)
            
            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # 累加损失
            train_total_loss += loss.item()
            train_det_loss += det_loss.item()
            train_reg_loss += reg_loss.item()
            
            # 更新进度条
            pbar.set_postfix({
                "total": train_total_loss/(pbar.n+1),
                "det": train_det_loss/(pbar.n+1),
                "reg": train_reg_loss/(pbar.n+1)
            })
        
        # 验证阶段（无梯度）
        model.eval()
        val_total_loss, val_det_loss, val_reg_loss = 0.0, 0.0, 0.0
        with torch.no_grad():
            pbar_val = tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [Val]")
            for batch in pbar_val:
                images = batch["image"].to(device)
                target_det = batch["detection_label"].to(device)
                target_reg = batch["regression_label"].to(device)
                
                pred_det, pred_reg = model(images)
                loss, det_loss, reg_loss = total_loss(pred_det, pred_reg, target_det, target_reg)
                
                val_total_loss += loss.item()
                val_det_loss += det_loss.item()
                val_reg_loss += reg_loss.item()
                
                pbar_val.set_postfix({
                    "val_total": val_total_loss/(pbar_val.n+1),
                    "val_det": val_det_loss/(pbar_val.n+1),
                    "val_reg": val_reg_loss/(pbar_val.n+1)
                })
        
        # 保存最佳模型
        avg_val_loss = val_total_loss / len(val_loader)
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save({
                "epoch": epoch+1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_loss": best_val_loss
            }, "best_fovea_model.pth")
            print(f"\nEpoch {epoch+1}: 最佳模型已保存 | 验证损失: {best_val_loss:.4f}")
    
    return model

# ====================== 主函数 ======================
def main():
    # 1. 加载标注数据
    location_df = pd.read_csv(TRAIN_LOCATION_PATH)
    fovea_df = pd.read_csv(FOVEA_GT_PATH)
    
    # 2. 划分训练/验证集（8:2）
    train_df, val_df = train_test_split(location_df, test_size=0.2, random_state=42)
    train_df = pd.merge(train_df, fovea_df, on="data", how="inner")
    val_df = pd.merge(val_df, fovea_df, on="data", how="inner")
    
    # 3. 创建数据加载器
    train_dataset = FoveaDataset(TRAIN_IMG_DIR, train_df, fovea_df, get_transforms(True))
    val_dataset = FoveaDataset(TRAIN_IMG_DIR, val_df, fovea_df, get_transforms(False))
    train_loader = DataLoader(train_dataset, BATCH_SIZE, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, BATCH_SIZE, shuffle=False, num_workers=4)
    
    # 4. 初始化模型和优化器
    model = FoveaModel().to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    
    # 5. 开始训练
    print(f"训练设备: {DEVICE} | 训练集数量: {len(train_dataset)} | 验证集数量: {len(val_dataset)}")
    train_model(model, train_loader, val_loader, optimizer, EPOCHS, DEVICE)
    
    # 6. 保存最终模型
    torch.save(model.state_dict(), "final_fovea_model.pth")
    print("\n训练完成！最终模型已保存为 final_fovea_model.pth")

if __name__ == "__main__":
    main()