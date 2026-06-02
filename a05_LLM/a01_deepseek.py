# Please install OpenAI SDK first: `pip3 install openai`
import os
from openai import OpenAI
from dotenv import load_dotenv

# 去当前文件路径下面加载，.env文件里面的环境变量
load_dotenv()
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
        {"role": "system", "content": "你是一个有用的AI助手"},
        {"role": "user", "content": "说一个脑筋急转弯"},
    ],
    stream=False,
    reasoning_effort="high",
    extra_body={"thinking": {"type": "enabled"}}
)

print(response.choices[0].message.content)