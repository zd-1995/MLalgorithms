from sklearn import datasets
from sklearn.metrics import accuracy_score,f1_score,precision_score,recall_score
import numpy as np

# Load dataset
datasets = datasets.load_iris()
X = datasets.data
y = datasets.target
#print(y.shape)

# initialize parameters
w = np.zeros(X.shape[1])
b = 0.0
learning_rate = 0.01
accuracy_list = []
precision_list = []
recall_list = []
f1_list = []

# Training loop
for epoch in range(100):

    # forward pass
    y_pred = X.dot(w) + b
    error = y_pred - y

    # gradient descent
    w_gradient = (2 / len(y)) * X.T.dot(error)
    b_gradient = (2 / len(y)) * error.sum()

    # update parameters
    w -= learning_rate * w_gradient
    b -= learning_rate * b_gradient

    # compute loss
    loss = (error ** 2).mean()
    print(f'Epoch {epoch}, Loss: {loss}')


    # compute metrics each epoch
    accuracy = accuracy_score(y, np.round(y_pred))
    accuracy_list.append(accuracy)
    precision = precision_score(y, np.round(y_pred), average='macro')
    precision_list.append(precision)
    recall = recall_score(y, np.round(y_pred), average='macro')
    recall_list.append(recall)
    f1 = f1_score(y, np.round(y_pred), average='macro')
    f1_list.append(f1)

    print(f'Accuracy: {accuracy}, Precision: {precision}, Recall: {recall}, F1: {f1}')

# compute metrics
print(f'Total = Accuracy: {np.mean(accuracy_list)}, Precision: {np.mean(precision_list)}, Recall: {np.mean(recall_list)}, F1: {np.mean(f1_list)}')
