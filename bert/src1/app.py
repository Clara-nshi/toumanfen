import requests
import streamlit as st

# 🌸 页面配置
st.set_page_config(page_title='满分分类小助手', page_icon='🌸', layout='centered')

# 🎀 可爱风 CSS
st.markdown("""
<style>
/* 整体背景渐变 */
.stApp {
    background: linear-gradient(135deg, #fce4ec 0%, #f3e5f5 50%, #e8eaf6 100%);
}

/* 标题样式 */
h1 {
    color: #ec407a !important;
    font-family: 'Comic Sans MS', cursive, sans-serif !important;
    text-align: center !important;
    font-size: 2.8rem !important;
    text-shadow: 2px 2px 4px rgba(236, 64, 122, 0.2);
    padding: 20px 0 !important;
}

/* 输入框圆角 */
.stTextInput > div > div > input {
    border-radius: 25px !important;
    border: 2px solid #f8bbd0 !important;
    padding: 15px 20px !important;
    font-size: 16px !important;
    background: #fff5f7 !important;
    transition: all 0.3s ease !important;
}
.stTextInput > div > div > input:focus {
    border-color: #ec407a !important;
    box-shadow: 0 0 15px rgba(236, 64, 122, 0.3) !important;
}

/* 按钮可爱风 */
.stButton > button {
    background: linear-gradient(135deg, #f48fb1, #ce93d8) !important;
    color: white !important;
    border: none !important;
    border-radius: 30px !important;
    padding: 12px 40px !important;
    font-size: 18px !important;
    font-weight: bold !important;
    cursor: pointer !important;
    transition: all 0.3s ease !important;
    box-shadow: 0 4px 15px rgba(244, 143, 177, 0.4) !important;
    letter-spacing: 2px !important;
}
.stButton > button:hover {
    transform: translateY(-3px) !important;
    box-shadow: 0 8px 25px rgba(244, 143, 177, 0.6) !important;
    background: linear-gradient(135deg, #f06292, #ab47bc) !important;
}
.stButton > button:active {
    transform: translateY(0) !important;
}

/* 成功/结果框 */
.result-box {
    background: linear-gradient(135deg, #fff9c4, #f0f4c3);
    border: 2px dashed #fdd835;
    border-radius: 20px;
    padding: 25px;
    margin-top: 20px;
    text-align: center;
    animation: bounceIn 0.6s ease;
}

/* 错误提示 */
.error-box {
    background: #ffebee;
    border: 2px solid #ef9a9a;
    border-radius: 20px;
    padding: 20px;
    margin-top: 20px;
    text-align: center;
    color: #c62828;
}

/* 提示小气泡 */
.hint-text {
    color: #b39ddb;
    font-size: 14px;
    text-align: center;
    margin-top: 8px;
    font-style: italic;
}

/* 卡片容器 */
.css-card {
    background: rgba(255, 255, 255, 0.75);
    backdrop-filter: blur(10px);
    border-radius: 25px;
    padding: 30px;
    box-shadow: 0 8px 32px rgba(236, 64, 122, 0.1);
    margin: 15px 0;
}

/* 装饰点点 */
.dot-decoration {
    text-align: center;
    font-size: 24px;
    letter-spacing: 8px;
    margin-bottom: 10px;
}

/* 动画 */
@keyframes bounceIn {
    0% { transform: scale(0.3); opacity: 0; }
    50% { transform: scale(1.05); }
    70% { transform: scale(0.95); }
    100% { transform: scale(1); opacity: 1; }
}

@keyframes float {
    0%, 100% { transform: translateY(0); }
    50% { transform: translateY(-10px); }
}

.floating-emoji {
    display: inline-block;
    animation: float 3s ease-in-out infinite;
    font-size: 40px;
}
</style>
""", unsafe_allow_html=True)

# 🌟 标题区
st.markdown('<div class="dot-decoration">✨ 🌸 ✨</div>', unsafe_allow_html=True)
st.markdown('<p style="text-align:center;"><span class="floating-emoji" style="animation-delay:0s">🐱</span> '
            '<span class="floating-emoji" style="animation-delay:0.5s">🎀</span> '
            '<span class="floating-emoji" style="animation-delay:1s">🐱</span></p>',
            unsafe_allow_html=True)

st.title('满分分类小助手 🌷')

# 📦 卡片区
st.markdown('<div class="css-card">', unsafe_allow_html=True)
st.markdown("""
<p style="text-align:center; color:#ab47bc; font-size:17px; line-height:2;">
嗨呀～把你的文本放进来<br>让我帮你看看它属于哪一类吧 <span style="font-size:22px;">🔍✨</span>
</p>
""", unsafe_allow_html=True)

text = st.text_input('在这里敲敲字吧~ ✏️', placeholder='随便写点啥...比如"今天天气真好呀"')

st.markdown('<p class="hint-text">💡 小提示：写的越多我认得越准哦～</p>', unsafe_allow_html=True)
st.markdown('</div>', unsafe_allow_html=True)

# 🚀 请求
url = 'http://127.0.0.1:8002/predict'

col1, col2, col3 = st.columns([1, 1.5, 1])
with col2:
    clicked = st.button('✨ 看看是啥分类 ✨', use_container_width=True)

if clicked:
    with st.spinner('正在努力辨认中... 🐾'):
        try:
            r = requests.post(url, json={'text': text})
            result = r.json()
            pred_class = result.get('pred_class', '未知')

            # 可爱的结果展示
            emoji_map = {
                '好评': '🎉',
                '差评': '😿',
                '投诉': '💢',
            }
            emoji = emoji_map.get(pred_class, '🌟')

            st.markdown(f"""
            <div class="result-box">
                <p style="font-size:50px; margin:0;">{emoji}</p>
                <p style="font-size:20px; color:#ad1457; margin:10px 0;">
                    我觉得它属于<span style="font-size:28px; font-weight:bold; color:#d81b60;">「{pred_class}」</span>
                </p>
                <p style="color:#999; font-size:13px;">( っ˶´꒳`˶)っ 希望没认错～</p>
            </div>
            """, unsafe_allow_html=True)

        except Exception as e:
            st.markdown(f"""
            <div class="error-box">
                <p style="font-size:40px;">😵</p>
                <p>呜哇～好像出了点小问题</p>
                <p style="font-size:12px; color:#ef9a9a;">后台服务没有启动哦，请先启动服务再试～</p>
            </div>
            """, unsafe_allow_html=True)

# 🌙 底部
st.markdown("""
<br><br>
<p style="text-align:center; color:#ce93d8; font-size:13px;">
  powered by FastText ｜ 每天都在努力变聪明中 🧸💕
</p>
""", unsafe_allow_html=True)