import math
import random

def sigmoid(x):
    return 1 / (1 + math.exp(-x))

def sigmoid_derivative(x):
    return x * (1 - x)

# Данные для XOR
X = [[0, 0], [0, 1], [1, 0], [1, 1]]
y = [0, 1, 1, 0]

# Инициализация весов
random.seed(42)
# Скрытый слой: 2 входа -> 4 нейрона
hidden_weights = [[random.uniform(-1, 1) for _ in range(4)] for _ in range(2)]
# Выходной слой: 4 нейрона -> 1 выход
output_weights = [random.uniform(-1, 1) for _ in range(4)]

learning_rate = 0.5
epochs = 10000

# Обучение
for epoch in range(epochs):
    for idx in range(4):
        # Прямой проход
        x1, x2 = X[idx]
        correct = y[idx]
        
        # Скрытый слой
        hidden_inputs = [
            x1 * hidden_weights[0][j] + x2 * hidden_weights[1][j]
            for j in range(4)
        ]
        hidden_outputs = [sigmoid(hi) for hi in hidden_inputs]
        
        # Выходной слой
        final_input = sum(hidden_outputs[j] * output_weights[j] for j in range(4))
        prediction = sigmoid(final_input)
        
        # Ошибка
        error = correct - prediction
        
        # Обратный проход (выходной слой)
        d_prediction = error * sigmoid_derivative(prediction)
        
        # Подкручиваем веса выходного слоя
        for j in range(4):
            output_weights[j] += hidden_outputs[j] * d_prediction * learning_rate
        
        # Обратный проход (скрытый слой)
        d_hidden = []
        for j in range(4):
            error_hidden = d_prediction * output_weights[j]
            d_hidden.append(error_hidden * sigmoid_derivative(hidden_outputs[j]))
        
        # Подкручиваем веса скрытого слоя
        for j in range(4):
            hidden_weights[0][j] += x1 * d_hidden[j] * learning_rate
            hidden_weights[1][j] += x2 * d_hidden[j] * learning_rate

# Проверка
print("Обучение завершено. Проверка:")
for x1, x2 in X:
    hidden_inputs = [
        x1 * hidden_weights[0][j] + x2 * hidden_weights[1][j]
        for j in range(4)
    ]
    hidden_outputs = [sigmoid(hi) for hi in hidden_inputs]
    final_input = sum(hidden_outputs[j] * output_weights[j] for j in range(4))
    result = sigmoid(final_input)
    print(f"{x1} XOR {x2} = {round(result)} (предсказано: {result:.4f})")