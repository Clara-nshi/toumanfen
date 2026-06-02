import torch
from transformers.utils import PaddingStrategy

from bert_classifer_model import BertClModel
from config import Config

# 初始化配置
conf = Config()

# 创建分类模型对象
model = BertClModel()

# 加载与训练模型参数
model.load_state_dict(torch.load(conf.model_save_path, map_location=conf.device, weights_only=True))

# 把模型传输到设备
model.to(conf.device)
model.eval()    # 设置模型为评估模式


# 定义预测函数
def predict_fn(data):
    """
    Bert 模型预测
    :param: data:{"text": "新闻标题"}
    :return: data:{"text": "新闻标题", "pred_class": "分类类型"}
    """
    # todo 1 获取数据
    text = data['text']
    # todo 2 分词
    tokens = conf.tokenizer.batch_encode_plus(
        [text],
        max_length=conf.pad_size,
        padding=PaddingStrategy.MAX_LENGTH,
        truncation=True
    )
    # todo 3 获取 input_ids attention_mask
    input_ids = tokens['input_ids']
    attention_mask = tokens['attention_mask']
    input_ids = torch.tensor(input_ids).to(conf.device)
    attention_mask = torch.tensor(attention_mask).to(conf.device)

    # 模型预测，禁止梯度计算
    with torch.no_grad():
        # 模型预测，前向传播
        logits = model.forward(input_ids, attention_mask)
        print(f"logits：{logits}")

        # 获取预测结果（归一化后的）
        logits = torch.softmax(logits, dim=-1)
        print(f"预测结果：{logits}")
        pred = torch.argmax(logits, dim=1)
        print(f"预测类别：{pred}")
        pred = pred.item()
        data['pred_class'] = conf.class_list[pred]
        print(f"预测类别：{data}")
        return data


if __name__ == '__main__':
    predict_fn({"text": "中国移动：四川2300个基站瘫痪"})






























