"""
植物幼苗分类系统 - 基于传统机器学习方法
适配数据集：dataset-for-task1
包含5个类别：Black-grass, Common wheat, Loose Silky-bent, Scentless Mayweed, Sugar beet
"""

import os
import cv2
import numpy as np
import pandas as pd
import joblib
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
import lightgbm as lgb
from xgboost import XGBClassifier
import warnings
warnings.filterwarnings("ignore")

# ============================
# 1. 路径配置
# ============================
BASE_DIR = './dataset-for-task1'
TRAIN_DIR = os.path.join(BASE_DIR, 'train')
TEST_DIR = os.path.join(BASE_DIR, 'test')
TRAIN_PROCESSED_DIR = './train_processed'
TEST_PROCESSED_DIR = './test_processed'
FEATURE_DIR = './features'
MODEL_DIR = './models'
RESULT_DIR = './results'

# 创建必要的目录
for dir_path in [TRAIN_PROCESSED_DIR, TEST_PROCESSED_DIR, FEATURE_DIR, MODEL_DIR, RESULT_DIR]:
    os.makedirs(dir_path, exist_ok=True)

# 类别映射（根据您的数据集）
CLASS_NAMES = {
    'Black-grass': 0,
    'Common wheat': 1,
    'Loose Silky-bent': 2,
    'Scentless Mayweed': 3,
    'Sugar beet': 4
}

NUM_CLASSES = len(CLASS_NAMES)

# ============================
# 2. 图像预处理函数
# ============================
def equalize_image(image):
    """图像均衡化"""
    if len(image.shape) == 3 and image.shape[2] == 3:
        b, g, r = cv2.split(image)
        b = cv2.equalizeHist(b)
        g = cv2.equalizeHist(g)
        r = cv2.equalizeHist(r)
        return cv2.merge((b, g, r))
    else:
        return cv2.equalizeHist(image)

def extract_green(image):
    """提取绿色部分（叶子）"""
    # 绿色范围（HSV颜色空间）
    lower_green = np.array([35, 40, 40])
    upper_green = np.array([90, 255, 255])

    # 转换到HSV空间
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # 创建掩膜
    mask = cv2.inRange(hsv, lower_green, upper_green)

    # 应用掩膜
    result = cv2.bitwise_and(image, image, mask=mask)

    return result

def preprocess_image(image, target_size=(128, 128)):
    """完整的图像预处理流程"""
    # 均衡化
    equ_img = equalize_image(image)

    # 提取绿色部分
    green_img = extract_green(equ_img)

    # 调整大小
    resized_img = cv2.resize(green_img, target_size)

    return resized_img

def preprocess_and_save(input_dir, output_dir, is_train=True):
    """预处理并保存图像"""
    image_list = []
    label_list = []

    if is_train:
        # 训练集：遍历每个类别文件夹
        classes = [c for c in os.listdir(input_dir) if c in CLASS_NAMES]
        print(f"找到训练类别: {classes}")

        for class_name in classes:
            class_dir = os.path.join(input_dir, class_name)
            output_class_dir = os.path.join(output_dir, class_name)
            os.makedirs(output_class_dir, exist_ok=True)

            image_files = [f for f in os.listdir(class_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

            print(f"处理类别 {class_name}: {len(image_files)} 张图片")

            for img_file in tqdm(image_files, desc=f"处理 {class_name}"):
                img_path = os.path.join(class_dir, img_file)

                # 读取图像
                image = cv2.imread(img_path)
                if image is None:
                    print(f"警告: 无法读取图像 {img_path}")
                    continue

                # 预处理
                processed_img = preprocess_image(image)

                # 保存处理后的图像
                output_path = os.path.join(output_class_dir, img_file)
                cv2.imwrite(output_path, processed_img)

                # 保存到列表
                image_list.append(processed_img)
                label_list.append(CLASS_NAMES[class_name])
    else:
        # 测试集：直接处理所有图片
        image_files = [f for f in os.listdir(input_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        print(f"找到测试图片: {len(image_files)} 张")

        for img_file in tqdm(image_files, desc="处理测试图片"):
            img_path = os.path.join(input_dir, img_file)

            # 读取图像
            image = cv2.imread(img_path)
            if image is None:
                print(f"警告: 无法读取图像 {img_path}")
                continue

            # 预处理
            processed_img = preprocess_image(image)

            # 保存处理后的图像
            output_path = os.path.join(output_dir, img_file)
            cv2.imwrite(output_path, processed_img)

            # 保存到列表
            image_list.append(processed_img)

    return image_list, label_list if is_train else image_list

# ============================
# 3. 特征提取函数 - 修复版本
# ============================
def extract_hog_features(image_list, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2)):
    """提取HOG特征 - 使用OpenCV替代scikit-image"""
    hog_features = []

    # 使用OpenCV的HOGDescriptor
    winSize = (128, 128)  # 图像大小
    blockSize = (32, 32)  # 块大小
    blockStride = (16, 16)  # 块步长
    cellSize = (16, 16)  # 单元格大小
    nbins = orientations  # 方向数

    hog = cv2.HOGDescriptor(winSize, blockSize, blockStride, cellSize, nbins)

    for image in tqdm(image_list, desc="提取HOG特征"):
        # 转换为灰度图
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        # 计算HOG特征
        hog_feat = hog.compute(gray)
        hog_features.append(hog_feat.flatten())

    return np.array(hog_features)

def extract_lbp_features(image_list, radius=3, n_points=24, method='uniform'):
    """提取LBP特征 - 自定义实现替代scikit-image"""
    lbp_features = []

    for image in tqdm(image_list, desc="提取LBP特征"):
        if len(image.shape) == 3:
            # 如果是彩色图像，对每个通道提取LBP特征然后拼接
            channel_features = []
            for i in range(3):
                # 简单的LBP实现
                gray = image[:, :, i]
                height, width = gray.shape
                lbp_image = np.zeros((height-2, width-2), dtype=np.uint8)

                # 基本的3x3 LBP
                for y in range(1, height-1):
                    for x in range(1, width-1):
                        center = gray[y, x]
                        code = 0
                        # 8个邻居点
                        neighbors = [
                            (y-1, x-1), (y-1, x), (y-1, x+1),
                            (y, x-1), (y, x+1),
                            (y+1, x-1), (y+1, x), (y+1, x+1)
                        ]

                        for idx, (ny, nx) in enumerate(neighbors):
                            if gray[ny, nx] >= center:
                                code |= 1 << idx

                        lbp_image[y-1, x-1] = code

                # 计算直方图
                hist, _ = np.histogram(lbp_image.ravel(), bins=256, range=(0, 256))
                hist = hist.astype("float")
                hist /= (hist.sum() + 1e-6)  # 归一化
                channel_features.extend(hist)

            lbp_features.append(channel_features)
        else:
            # 灰度图像
            gray = image
            height, width = gray.shape
            lbp_image = np.zeros((height-2, width-2), dtype=np.uint8)

            # 基本的3x3 LBP
            for y in range(1, height-1):
                for x in range(1, width-1):
                    center = gray[y, x]
                    code = 0
                    # 8个邻居点
                    neighbors = [
                        (y-1, x-1), (y-1, x), (y-1, x+1),
                        (y, x-1), (y, x+1),
                        (y+1, x-1), (y+1, x), (y+1, x+1)
                    ]

                    for idx, (ny, nx) in enumerate(neighbors):
                        if gray[ny, nx] >= center:
                            code |= 1 << idx

                    lbp_image[y-1, x-1] = code

            # 计算直方图
            hist, _ = np.histogram(lbp_image.ravel(), bins=256, range=(0, 256))
            hist = hist.astype("float")
            hist /= (hist.sum() + 1e-6)
            lbp_features.append(hist)

    return np.array(lbp_features)

def extract_color_histogram(image_list, bins=32):
    """提取颜色直方图特征"""
    hist_features = []

    for image in tqdm(image_list, desc="提取颜色直方图"):
        if len(image.shape) == 3:
            # 对每个颜色通道计算直方图
            hist_channels = []
            for i in range(3):
                hist = cv2.calcHist([image], [i], None, [bins], [0, 256])
                cv2.normalize(hist, hist)
                hist_channels.extend(hist.flatten())
            hist_features.append(hist_channels)
        else:
            # 灰度图像
            hist = cv2.calcHist([image], [0], None, [bins], [0, 256])
            cv2.normalize(hist, hist)
            hist_features.append(hist.flatten())

    return np.array(hist_features)

def extract_all_features(image_list):
    """提取所有特征并拼接"""
    print("开始提取特征...")

    # 提取HOG特征
    hog_features = extract_hog_features(image_list)
    print(f"HOG特征形状: {hog_features.shape}")

    # 提取LBP特征
    lbp_features = extract_lbp_features(image_list)
    print(f"LBP特征形状: {lbp_features.shape}")

    # 提取颜色直方图特征
    color_features = extract_color_histogram(image_list)
    print(f"颜色特征形状: {color_features.shape}")

    # 拼接所有特征
    all_features = np.hstack([hog_features, lbp_features, color_features])
    print(f"总特征形状: {all_features.shape}")

    return all_features

# ============================
# 4. 特征处理函数
# ============================
def normalize_features(features):
    """标准化特征"""
    scaler = StandardScaler()
    normalized_features = scaler.fit_transform(features)
    return normalized_features, scaler

def reduce_dimension(features, n_components=100):
    """PCA降维"""
    pca = PCA(n_components=n_components, random_state=42)
    reduced_features = pca.fit_transform(features)

    # 打印解释的方差比例
    explained_variance = np.sum(pca.explained_variance_ratio_)
    print(f"降维后特征形状: {reduced_features.shape}")
    print(f"累计解释方差比例: {explained_variance:.4f}")

    return reduced_features, pca

# ============================
# 5. 模型训练函数 - 修复版本
# ============================
def train_xgboost(X_train, y_train, X_val, y_val):
    """训练XGBoost模型"""
    print("\n训练XGBoost模型...")

    model = XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.1,
        objective='multi:softmax',
        num_class=NUM_CLASSES,
        random_state=42,
        n_jobs=-1,
        eval_metric='mlogloss'
    )

    # 简化版本
    model.fit(X_train, y_train)

    return model

def train_random_forest(X_train, y_train):
    """训练随机森林模型"""
    print("\n训练随机森林模型...")

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        random_state=42,
        n_jobs=-1,
        class_weight='balanced'
    )

    model.fit(X_train, y_train)
    return model

def train_lightgbm(X_train, y_train, X_val, y_val):
    """训练LightGBM模型"""
    print("\n训练LightGBM模型...")

    model = lgb.LGBMClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.1,
        num_class=NUM_CLASSES,
        random_state=42,
        n_jobs=-1
    )

    # 简化版本
    model.fit(X_train, y_train)

    return model

def evaluate_model(model, X_test, y_test, model_name="模型"):
    """评估模型性能"""
    print(f"\n评估{model_name}...")

    # 预测
    y_pred = model.predict(X_test)

    # 计算准确率
    accuracy = np.mean(y_pred == y_test)
    print(f"{model_name}准确率: {accuracy:.4f}")

    # 分类报告
    print("\n分类报告:")
    print(classification_report(y_test, y_pred,
                               target_names=list(CLASS_NAMES.keys())))

    return accuracy, y_pred

# ============================
# 6. 主流程
# ============================
def main():
    # 1. 预处理训练集图像
    print("=" * 50)
    print("步骤1: 预处理训练集图像")
    print("=" * 50)

    train_images, train_labels = preprocess_and_save(
        TRAIN_DIR, TRAIN_PROCESSED_DIR, is_train=True
    )

    print(f"训练集: {len(train_images)} 张图片")
    print(f"训练标签: {len(train_labels)} 个")

    # 2. 提取训练集特征
    print("\n" + "=" * 50)
    print("步骤2: 提取训练集特征")
    print("=" * 50)

    train_features = extract_all_features(train_images)

    # 3. 特征处理和降维
    print("\n" + "=" * 50)
    print("步骤3: 特征处理和降维")
    print("=" * 50)

    # 标准化
    normalized_features, scaler = normalize_features(train_features)

    # 降维（如果特征维度太高）
    if normalized_features.shape[1] > 100:
        reduced_features, pca = reduce_dimension(normalized_features, n_components=100)
    else:
        reduced_features = normalized_features
        pca = None

    # 保存特征处理器
    joblib.dump(scaler, os.path.join(MODEL_DIR, 'feature_scaler.pkl'))
    if pca:
        joblib.dump(pca, os.path.join(MODEL_DIR, 'feature_pca.pkl'))

    # 4. 划分训练集和验证集
    print("\n" + "=" * 50)
    print("步骤4: 划分训练集和验证集")
    print("=" * 50)

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)

    for train_idx, val_idx in sss.split(reduced_features, train_labels):
        X_train = reduced_features[train_idx]
        X_val = reduced_features[val_idx]
        y_train = np.array(train_labels)[train_idx]
        y_val = np.array(train_labels)[val_idx]

    print(f"训练集大小: {X_train.shape[0]}")
    print(f"验证集大小: {X_val.shape[0]}")

    # 5. 训练多个模型并选择最佳模型
    print("\n" + "=" * 50)
    print("步骤5: 训练模型")
    print("=" * 50)

    # 训练XGBoost
    xgb_model = train_xgboost(X_train, y_train, X_val, y_val)
    xgb_acc, xgb_pred = evaluate_model(xgb_model, X_val, y_val, "XGBoost")

    # 训练随机森林
    rf_model = train_random_forest(X_train, y_train)
    rf_acc, rf_pred = evaluate_model(rf_model, X_val, y_val, "随机森林")

    # 训练LightGBM
    lgb_model = train_lightgbm(X_train, y_train, X_val, y_val)
    lgb_acc, lgb_pred = evaluate_model(lgb_model, X_val, y_val, "LightGBM")

    # 选择最佳模型
    model_accuracies = {
        'XGBoost': xgb_acc,
        'RandomForest': rf_acc,
        'LightGBM': lgb_acc
    }

    best_model_name = max(model_accuracies, key=model_accuracies.get)
    print(f"\n最佳模型: {best_model_name} (准确率: {model_accuracies[best_model_name]:.4f})")

    # 保存最佳模型
    if best_model_name == 'XGBoost':
        best_model = xgb_model
    elif best_model_name == 'RandomForest':
        best_model = rf_model
    else:
        best_model = lgb_model

    joblib.dump(best_model, os.path.join(MODEL_DIR, 'best_model.pkl'))
    print(f"最佳模型已保存到: {os.path.join(MODEL_DIR, 'best_model.pkl')}")

    # 6. 预处理和预测测试集
    print("\n" + "=" * 50)
    print("步骤6: 预测测试集")
    print("=" * 50)

    # 预处理测试图像
    test_images, _ = preprocess_and_save(
        TEST_DIR, TEST_PROCESSED_DIR, is_train=False
    )

    print(f"测试集: {len(test_images)} 张图片")

    # 提取测试集特征
    test_features_raw = extract_all_features(test_images)

    # 使用训练时的scaler和pca处理测试特征
    test_features_normalized = scaler.transform(test_features_raw)

    if pca:
        test_features = pca.transform(test_features_normalized)
    else:
        test_features = test_features_normalized

    # 预测测试集
    test_predictions = best_model.predict(test_features)

    # 获取预测的类别名称
    reverse_class_map = {v: k for k, v in CLASS_NAMES.items()}
    test_predicted_classes = [reverse_class_map[pred] for pred in test_predictions]

    # 7. 保存预测结果
    print("\n" + "=" * 50)
    print("步骤7: 保存预测结果")
    print("=" * 50)

    # 获取测试图片文件名（不带路径）
    test_files = [f for f in os.listdir(TEST_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

    # 确保顺序一致
    if len(test_files) != len(test_predicted_classes):
        print(f"警告: 测试文件数量({len(test_files)})与预测数量({len(test_predicted_classes)})不匹配")
        # 使用数字ID
        test_ids = list(range(1, len(test_predicted_classes) + 1))
    else:
        # 使用文件名作为ID（不带扩展名）
        test_ids = [os.path.splitext(f)[0] for f in test_files]

    # 创建结果DataFrame
    results_df = pd.DataFrame({
        'ID': test_ids,
        'Category': test_predicted_classes
    })

    # 保存到CSV
    result_path = os.path.join(RESULT_DIR, 'predictions.csv')
    results_df.to_csv(result_path, index=False)

    print(f"预测结果已保存到: {result_path}")
    print(f"\n预测结果预览:")
    print(results_df.head(10))

    # 8. 可视化部分结果
    print("\n" + "=" * 50)
    print("步骤8: 可视化部分预测结果")
    print("=" * 50)

    # 随机选择一些测试图片展示
    num_samples = min(9, len(test_images))
    indices = np.random.choice(len(test_images), num_samples, replace=False)

    fig, axes = plt.subplots(3, 3, figsize=(12, 12))
    fig.suptitle('测试集预测结果示例', fontsize=16)

    for idx, ax in enumerate(axes.flat):
        if idx < num_samples:
            img_idx = indices[idx]
            img = test_images[img_idx]

            # 显示图像
            if len(img.shape) == 3:
                ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            else:
                ax.imshow(img, cmap='gray')

            # 显示预测结果
            pred_class = test_predicted_classes[img_idx]
            ax.set_title(f"预测: {pred_class}")
            ax.axis('off')

    plt.tight_layout()
    plt.savefig(os.path.join(RESULT_DIR, 'prediction_samples.png'))
    plt.show()

    print("完成!")

    return best_model, results_df

# ============================
# 执行主函数
# ============================
if __name__ == "__main__":
    print("植物幼苗分类系统")
    print(f"类别: {list(CLASS_NAMES.keys())}")

    # 运行主流程
    best_model, results = main()