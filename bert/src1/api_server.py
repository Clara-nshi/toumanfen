from flask import Flask, request, jsonify
from predict_fun import predict_fn


# 创建Flask对象
app = Flask("bert")


@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    print(data)
    pred = predict_fn(data)
    return jsonify(pred)


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=8002, debug=True, use_reloader=False)


