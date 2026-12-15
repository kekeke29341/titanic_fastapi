# Titanic 生存予測 API

Kaggle の Titanic を題材にした FastAPI の試作です。同期エンドポイントと、バックグラウンドジョブの非同期エンドポイントを分けています。学習済みモデルは同梱していません。

## 構成

```
app/main.py                 API（uvicorn の入口）
app/models/prediction.py    リクエストと応答
app/models/job.py           非同期ジョブ
app/services/ml_model.py    model.pkl / preprocessor.pkl の読み込みと推論
app/services/job_manager.py ジョブの保持
app/utils/preprocessing.py  前処理
app/config.py               環境変数（API 本体は未使用）
ml/train.py                 LightGBM の学習スクリプト
ml/model_artifacts/         学習結果の置き場
```

以前はハイフン付きのファイル名がルートに並び、`app.*` の import と一致していませんでした。今の配置が import の正です。

## 動かし方

予測 API は `ml/model_artifacts/model.pkl` と `preprocessor.pkl` が必要です。学習データ `data/titanic.csv` を用意してから学習します。

```bash
pip install -r requirements.txt
python ml/train.py
uvicorn app.main:app --reload
```

`ml/train.py` はデータパスを引数で受け取る関数が中心で、CSV を置いただけでは学習は始まりません。`load_data` / `train_model` を呼び出してください。

Docker は依存のインストールと API 起動だけを行います。イメージのビルド時には学習しません。

```bash
docker compose up --build
```

起動後のヘルスチェックは `GET /` です。予測は `POST /titanic_sync` です。
