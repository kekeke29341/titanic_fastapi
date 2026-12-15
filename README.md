# Titanic 生存予測 API

乗客の属性を受け取り、生存を 0/1 と確率で返す FastAPI です。同期と、ジョブ ID を返す非同期の二本です。

学習と推論で前処理を共有します。`ml/train.py` が学習データだけで前処理を fit し、`model.pkl` と `preprocessor.pkl` を書きます。API はその二つを読んで変換してから予測します。

## 構成

```
app/main.py                  ルート、同期、非同期、ジョブ参照
app/models/                  リクエストとジョブ
app/services/ml_model.py     保存済みモデルの読み込み
app/services/job_manager.py  プロセス内のジョブ表
app/utils/preprocessing.py   列の変換
ml/train.py                  学習
data/sample_titanic.csv      動作確認用の小さい CSV
ml/model_artifacts/          学習結果
```

## 使い方

```bash
pip install -r requirements.txt
python ml/train.py
uvicorn app.main:app --reload
```

`GET /` が起動確認、`POST /titanic_sync` が予測、`POST /titanic_async` がジョブ作成、`GET /jobs/{job_id}` が結果です。

Kaggle の CSV で学習するときは列名の大文字を問いません。

```bash
python ml/train.py --data data/titanic.csv
```

Docker は学習しません。先に `python ml/train.py` してから `docker compose up --build` してください。
