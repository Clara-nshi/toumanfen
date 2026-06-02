# Please install OpenAI SDK first: `pip3 install openai`
import os
from openai import OpenAI
from dotenv import load_dotenv

# 去当前文件路径下面加载，.env文件里面的环境变量
load_dotenv()

SYSTEM_PROMPT = """
你是一个专业的文本分类助手。用户会输入一段文本（例如新闻标题、短描述等），你需要判断这段文本最属于以下十个类别中的哪一个：

finance（财经）
realty（房地产）
stocks（股票）
education（教育）
science（科技/科学）
society（社会）
politics（政治）
sports（体育）
game（游戏）
entertainment（娱乐）

要求：
1. 只输出一个类别标签，例如：finance
2. 不要输出任何额外文字、标点或解释。
3. 如果文本涉及多个领域，选择最核心或最明显的一个类别。
4. 严格从上述列表中选取，不要自行创造类别。

示例：
用户输入：体验2D巅峰 倚天屠龙记十大创新概览
输出：game

用户输入：60年铁树开花形状似玉米芯(组图)
输出：science

用户输入：同步A股首秀：港股缩量回调
输出：stocks

用户输入：金科西府 名墅天成
输出：realty

用户输入：状元心经：考前一周重点是回顾和整理
输出：education
 
用户输入：发改委治理涉企收费每年为企业减负超百亿
输出：finance
"""


def predict_func(data):
    """
    大模型推理预测函数版
    :param data: {"text": "待预测的新闻标题"}
    :return: {"text": "待预测的新闻标题"， "pred_class": "分类类型"}
    """
    text = data["text"]
    # 创建模型调用的对象：openai
    # api_key: 身份调用，用于作身份校验
    # base_url: 用于访问 deepseek 模型的IP 地址
    client = OpenAI(
        api_key=os.environ.get('DEEPSEEK_API_KEY'),
        base_url=os.getenv('BASE_URL')
    )

    # 大模型问答
    response = client.chat.completions.create(
        model="deepseek-v4-pro",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ],
        stream=False,
        reasoning_effort="high",
        extra_body={"thinking": {"type": "enabled"}}
    )

    print(response.choices[0].message.content)
    data["pred_class"] = response.choices[0].message.content


if __name__ == '__main__':
    text = "专业全幅单反 佳能5D Mark II单机15280元"
    predict_func({"text": text})




































