from sklearn import datasets
from sklearn.metrics import accuracy_score,f1_score,precision_score,recall_score
from sklearn.preprocessing import StandardScaler
import numpy as np

# Load dataset
datasets = datasets.load_iris()
X = datasets.data
y = datasets.target

# standardize features
scaler = StandardScaler()
X = scaler.fit_transform(X)
X = X[y < 2]
y = y[y < 2]

# initialize parameters
w = np.zeros(X.shape[1])
b = 0.0
learning_rate = 0.01
accuracy_list = []
precision_list = []
recall_list = []
f1_list = []
loss_list = []

# Sigmoid function
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# Prediction function
def predict(X, w, b, threshold=0.5):
    return (sigmoid(X.dot(w) + b) >= threshold).astype(int)

# Training loop
for epoch in range(100):

    # forward pass
    z = X.dot(w) + b
    y_pred = sigmoid(z)
    error = y_pred - y

    # gradient descent
    w_gradient = (1 / len(y)) * X.T.dot(error)
    b_gradient = (1 / len(y)) * error.sum()

    # update parameters
    w -= learning_rate * w_gradient
    b -= learning_rate * b_gradient

    # compute loss (binary cross-entropy)
    loss = - (y * np.log(y_pred + 1e-15) + (1 - y) * np.log(1 - y_pred + 1e-15)).mean()
    loss_list.append(loss)

    # convert predictions to class labels
    y_pred_class = predict(X, w, b)

    # compute metrics each epoch
    accuracy = accuracy_score(y, y_pred_class)
    accuracy_list.append(accuracy)
    precision = precision_score(y, y_pred_class, average='macro', zero_division=0)
    precision_list.append(precision)
    recall = recall_score(y, y_pred_class, average='macro', zero_division=0)
    recall_list.append(recall)
    f1 = f1_score(y, y_pred_class, average='macro', zero_division=0)
    f1_list.append(f1)

    print(f'Loss: {loss}, Accuracy: {accuracy}, Precision: {precision}, Recall: {recall}, F1: {f1}')

# compute metrics
print(f'Total = Loss: {np.mean(loss_list)}, Accuracy: {np.mean(accuracy_list)}, Precision: {np.mean(precision_list)}, Recall: {np.mean(recall_list)}, F1: {np.mean(f1_list)}')

