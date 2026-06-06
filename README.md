# Bayes Study Log

ピーターホフのベイズ本を読むための、ローカル用プロトタイプです。
ページ数、日付、前回から何日空いたか、自分のメモ、質問、AI解説、理解度を SQLite に保存します。

## セットアップ

```bash
cd bayes_study_app
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

`.env` を開いて、`OPENAI_API_KEY` に自分のAPIキーを入れます。
APIキーはGitHubなどに上げないでください。

## 起動

```bash
streamlit run app.py
```

ブラウザでローカルアプリが開きます。

## メモ

- 本文の長い貼り付けは避けて、自分のメモや詰まった式を中心に入れる想定です。
- 同じページの解説はDBに保存されるので、毎回APIを呼ばずに読み返せます。
- モデルは `.env` の `OPENAI_MODEL` で変更できます。
