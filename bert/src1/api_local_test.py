import requests

url = "http://127.0.0.1:8002/predict"

if __name__ == '__main__':
    data = {"text": "收评：沪基指大跌3.68% 全天震荡下挫"}

    res = requests.post(url, json=data)
    print(res.json())