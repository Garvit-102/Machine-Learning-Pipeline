import pandas as pd
import yaml
import os
from sklearn.metrics import accuracy_score
import pickle
import mlflow
from urllib.parse import urlparse

os.environ['MLFLOW_TRACKING_URI'] = "https://dagshub.com/garvitg9521/machinelearningpipeline.mlflow"
os.environ['MLFLOW_TRACKING_USERNAME'] = "garvitg9521"
os.environ['MLFLOW_TRACKING_PASSWORD'] = "dda97792a36f6e17bed73ded75a54e9a1cee0fb7"

params = yaml.safe_load(open("params.yaml"))["train"]

def evaluate(data_path,model_path):
    data=pd.read_csv(data_path)
    X=data.drop(columns=['Outcome'])
    y=data['Outcome']

    mlflow.set_tracking_uri("https://dagshub.com/garvitg9521/machinelearningpipeline.mlflow")

    model = pickle.load(open(model_path,'rb'))

    predictions=model.predict(X)
    accuracy=accuracy_score(y,predictions)

    mlflow.log_metric("accuracy",accuracy)
    print(f"Model accuracy:{accuracy}")

if __name__=="__main__":
    evaluate(params['data'],params['model'])