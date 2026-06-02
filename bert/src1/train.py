import os
import sys
import ctypes

# === IDE 环境 CUDA DLL 诊断 & 修复 ===
_torch_lib = r"C:\Users\acer\anaconda3\envs\fullmarks\Lib\site-packages\torch\lib"

# 方法1：os.add_dll_directory
if os.path.isdir(_torch_lib):
    os.add_dll_directory(_torch_lib)
    print(f"[诊断] add_dll_directory 已添加: {_torch_lib}")

# 方法2：手动 ctypes 预加载 CUDA 核心 DLL
_cuda_dlls = ["cudart64_12.dll", "cublas64_12.dll", "cublasLt64_12.dll", "cusparse64_12.dll"]
for _dll in _cuda_dlls:
    _dll_path = os.path.join(_torch_lib, _dll)
    if os.path.exists(_dll_path):
        try:
            ctypes.CDLL(_dll_path)
        except Exception as e:
            print(f"[警告] 加载 {_dll} 失败: {e}")
    else:
        print(f"[警告] {_dll} 不存在: {_dll_path}")

# 方法3：直接把 torch\lib 加入 PATH 环境变量（Windows DLL 搜索优先级最高）
_old_path = os.environ.get("PATH", "")
if _torch_lib not in _old_path:
    os.environ["PATH"] = _torch_lib + os.pathsep + _old_path
    print(f"[诊断] PATH 已添加 torch\\lib")

# 也加上 CUDA 的 bin 目录
_cuda_bin = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.2\bin"
if os.path.isdir(_cuda_bin) and _cuda_bin not in os.environ.get("PATH", ""):
    os.environ["PATH"] = _cuda_bin + os.pathsep + os.environ["PATH"]
    print(f"[诊断] PATH 已添加 CUDA bin: {_cuda_bin}")

# 检查关键环境变量
_cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "<未设置>")
print(f"[诊断] CUDA_VISIBLE_DEVICES={_cuda_visible}")

# 列出 torch\lib 下的 DLL 数量
_torch_dlls = [f for f in os.listdir(_torch_lib) if f.endswith('.dll')] if os.path.isdir(_torch_lib) else []
print(f"[诊断] torch\\lib 下有 {len(_torch_dlls)} 个 DLL 文件")

import torch
print(f"[诊断] torch.__file__ = {torch.__file__}")
print(f"[诊断] torch.version.cuda = {torch.version.cuda}")

# 详细诊断 CUDA 可用性
print(f"[诊断] torch.cuda.is_available() = {torch.cuda.is_available()}")
print(f"[诊断] torch.cuda.device_count() = {torch.cuda.device_count()}")
try:
    print(f"[诊断] torch._C._cuda_isAvailable() = {torch._C._cuda_isAvailable()}")
except Exception as e:
    print(f"[诊断] _cuda_isAvailable 异常: {e}")

# 尝试获取 CUDA 错误信息
try:
    torch._C._cuda_init()
    print("[诊断] _cuda_init() 成功！")
except Exception as e:
    print(f"[诊断] _cuda_init() 失败: {e}")
import torch.nn as nn
from torch.optim import AdamW
from sklearn.metrics import classification_report, f1_score, accuracy_score, precision_score, recall_score
from tqdm import tqdm
from config import Config
from utils import build_dataloader
from bert_classifer_model import BertClModel
from model2dev_util import model2dev

# 加载配置对象，包含模型参数、路径等
conf = Config()


# 定义模型训练函数
def model2train():
    """
    Bert模型训练函数，模型保存
    :return:
    """
    # 4个准备
    # 1.1 准备数据
    train_dataloader, test_dataloader, dev_dataloader = build_dataloader()
    # 1.2 准备模型并发送到设备
    model = BertClModel().to(conf.device)
    # 1.3 准备损失函数，使用：交叉熵损失
    criterion = nn.CrossEntropyLoss()
    # 1.4 准备优化器
    optimizer = AdamW(model.parameters(), lr=conf.learning_rate)

    # 定义最好的 f1 值，初始值为 0
    best_f1 = 0.0

    # 两个循环
    # todo 2.1 外循环：轮次
    for epoch in range(conf.num_epochs):
        # 设置模型为训练模式
        model.train()
        # 初始化累计损失， 初始化训练集和真实标签
        total_loss = 0.0
        train_preds, train_labels = [], []
        # todo 2.2 内循环：批次
        for i, batch in enumerate(tqdm(train_dataloader, desc=f"训练集训练中...")):
            # 获取数据，批次数据 input_idx, attention_mask, labels
            input_idx, attention_mask, token_type_ids, labels = batch

            # 把数据传输到对应的设备
            input_idx = input_idx.to(conf.device)
            attention_mask = attention_mask.to(conf.device)
            labels = labels.to(conf.device)
            # 五个关键核心
            # todo 3.1 前向传播 获取预测结果
            logits = model(input_idx, attention_mask)
            # todo 3.2 计算损失
            loss = criterion(logits, labels)
            # 计算累积损失
            total_loss += loss.item()
            # todo 3.3
            optimizer.zero_grad()
            # todo 3.4
            loss.backward()
            # todo 3.5
            optimizer.step()

            # 获取预测
            y_pred_list = torch.argmax(logits, dim=1)

            # 把数据传输到cpu设备上，转为列表，减少GPU内存的占用，防止显存溢出
            train_preds.extend(y_pred_list.cpu().tolist())
            train_labels.extend(labels.cpu().tolist())

            # 将10个批次打印一次损失值，同时最后一个批次也会打印数据
            if (i + 1) % 10 == 0 or i == len(train_dataloader) - 1:
                print(f"训练集第{i + 1}批次损失值：{loss.item()}")

                # 计算批次准确率
                train_acc = accuracy_score(train_labels, train_preds)
                # 计算批次f1值
                train_f1 = f1_score(train_labels, train_preds, average="macro")

                # 计算平均损失值
                batch_count = i % 10 + 1
                avg_loss = total_loss / batch_count

                # 清空累计损失和预测和真实标签
                print(
                    f"\nEpoch: {epoch + 1}, Batch: {i + 1}, Loss: {avg_loss:.4f}, acc:{train_acc:.4f}, f1:{train_f1:.4f}")

                total_loss = 0.0
                train_preds, train_labels = [], []  # 存储训练集预测和真实标签
            # 8.15 每100个批次，计算验证集指标，打印，保存模型
            if (i + 1) % 100 == 0 or i == len(train_dataloader) - 1:
                # 8.16 计算在测试集的评估报告，准确率，精确率，召回率，f1值
                report, f1score, accuracy, precision, recall = model2dev(model, dev_dataloader, conf.device)
                print("验证集评估报告：\n", report)
                print(
                    f"验证集f1，accuracy, precision, recall: {f1score:.4f}, {accuracy:.4f}, {precision:.4f}, {recall:.4f}")
                # 8.17 将模型设置为训练模式
                model.train()
                # 8.18 如果验证F1分数优于历史最佳，保存模型
                if f1score > best_f1:
                    # 8.19 更新历史最佳F1分数
                    best_f1 = f1score
                    # 8.20 保存模型
                    torch.save(model.state_dict(), conf.model_save_path)
                    print("保存模型, f1score:", best_f1)


if __name__ == '__main__':
    model2train()

