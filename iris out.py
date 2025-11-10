#아이리스 데이터셋 활용

#data는 랜덤하게 섞는게 더 좋음 -> 따라서 shuffle = true
#n_class=3, 데이터셋의  칼럼이 3개이상이다.
#Conv1d -> 입력 채널과  출력 채널을 (데이터 입출력  개수)  맞춤
#RELU -> 음수는 양수로 출력 하고, 양수는 그대로 출력
#nn.Dropout -> 데이터셋이 과적합 되는 것을 방지하기 위함
#flatten -> 다차원 배열을 (평평하게) 1차원 배열로 바꾸어줌
#optimizer는 항상 backwards 위해 존재 해야함
#y_pred = out.argmax(dim =1).float()


import numpy as np
from sklearn.datasets import load_iris
import sklearn.model_selection as ms

iris_data = load_iris()
X,y = iris_data.data, iris_data.target
x_train, x_test, y_train, y_test = ms
