# app.py
import base64
import os
import sqlite3
from datetime import date, datetime
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI


# =========================
# 初期設定
# =========================

APP_DIR = Path(__file__).parent
DB_PATH = APP_DIR / "bayes_study.db"

load_dotenv(APP_DIR / ".env", override=True)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY が読めていません。.env を確認してね。")

st.set_page_config(
    page_title="Bayes Study App",
    page_icon="📘",
    layout="wide",
)

# =========================
# DB
# =========================

def get_conn():
    return sqlite3.connect(DB_PATH)


def init_db():
    conn = get_conn()
    cur = conn.cursor()

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS study_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            book_title TEXT NOT NULL,
            page_start INTEGER NOT NULL,
            page_end INTEGER NOT NULL,
            studied_at TEXT NOT NULL,
            summary_memo TEXT,
            question TEXT,
            ai_explanation TEXT,
            understanding INTEGER,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )

    conn.commit()
    conn.close()


def add_study_log(
    book_title: str,
    page_start: int,
    page_end: int,
    studied_at: str,
    summary_memo: str,
    question: str,
    ai_explanation: str,
    understanding: int,
):
    now = datetime.now().isoformat(timespec="seconds")

    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO study_logs (
            book_title,
            page_start,
            page_end,
            studied_at,
            summary_memo,
            question,
            ai_explanation,
            understanding,
            created_at,
            updated_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            book_title,
            page_start,
            page_end,
            studied_at,
            summary_memo,
            question,
            ai_explanation,
            understanding,
            now,
            now,
        ),
    )
    conn.commit()
    conn.close()


def load_logs() -> pd.DataFrame:
    conn = get_conn()
    df = pd.read_sql_query(
        """
        SELECT
            id,
            book_title,
            page_start,
            page_end,
            studied_at,
            summary_memo,
            question,
            ai_explanation,
            understanding,
            created_at,
            updated_at
        FROM study_logs
        ORDER BY studied_at DESC, id DESC
        """,
        conn,
    )
    conn.close()
    return df


def get_last_studied_date() -> Optional[date]:
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("SELECT studied_at FROM study_logs ORDER BY studied_at DESC, id DESC LIMIT 1")
    row = cur.fetchone()
    conn.close()

    if not row:
        return None

    return datetime.strptime(row[0], "%Y-%m-%d").date()


def get_log_by_id(log_id: int) -> Optional[dict]:
    conn = get_conn()
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    cur.execute("SELECT * FROM study_logs WHERE id = ?", (log_id,))
    row = cur.fetchone()
    conn.close()

    if row is None:
        return None

    return dict(row)


# =========================
# OpenAI
# =========================

def get_openai_client() -> OpenAI:
    if not OPENAI_API_KEY:
        raise RuntimeError(
            "OPENAI_API_KEY が設定されていません。.env に OPENAI_API_KEY=sk-... を書いてください。"
        )
    return OpenAI(api_key=OPENAI_API_KEY)


def build_text_prompt(
    book_title: str,
    page_start: int,
    page_end: int,
    summary_memo: str,
    question: str,
) -> str:
    return f"""
あなたはベイズ統計の家庭教師です。
ユーザーは Peter Hoff のベイズ統計の教科書を勉強しています。

対象読者:
- ソフトウェアエンジニア
- 微積分、線形代数、確率を学習中
- 数式の意味を直感から理解したい

説明方針:
- 日本語で説明する
- まず直感を説明する
- 次に式があれば1行ずつ意味を説明する
- 離散型と連続型の違いが必要なら補う
- いきなり測度論に行かない
- 数式は省略しすぎない
- 本文の長い丸写しはしない
- 最後に「このページで覚えること」を3つ出す
- 最後に確認問題を1つ出す

本:
{book_title}

ページ:
{page_start} 〜 {page_end}

ユーザーのメモ:
{summary_memo}

ユーザーの質問:
{question}
""".strip()


def generate_text_explanation(
    book_title: str,
    page_start: int,
    page_end: int,
    summary_memo: str,
    question: str,
) -> str:
    client = get_openai_client()

    prompt = build_text_prompt(
        book_title=book_title,
        page_start=page_start,
        page_end=page_end,
        summary_memo=summary_memo,
        question=question,
    )

    response = client.responses.create(
        model=OPENAI_MODEL,
        input=[
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": prompt},
                ],
            }
        ],
    )

    return response.output_text


def image_bytes_to_data_url(image_bytes: bytes, mime_type: str) -> str:
    image_b64 = base64.b64encode(image_bytes).decode("utf-8")
    return f"data:{mime_type};base64,{image_b64}"


def build_image_prompt(
    book_title: str,
    page_start: int,
    page_end: int,
    summary_memo: str,
    question: str,
) -> str:
    return f"""
あなたはベイズ統計の家庭教師です。
ユーザーは Peter Hoff のベイズ統計の教科書を勉強しています。

これから本のページ画像が渡されます。
画像を読み取り、ユーザーが理解できるように説明してください。

対象読者:
- ソフトウェアエンジニア
- 微積分、線形代数、確率を学習中
- 数式の意味を直感から理解したい

説明方針:
- 日本語で説明する
- まず「このページで何を説明しているか」を要約する
- 数式があれば、1行ずつ意味を説明する
- 記号の意味を丁寧に説明する
- 離散型と連続型の違いが必要なら補う
- いきなり測度論に行かない
- 例え話を使う
- 本文の長い丸写しはしない
- 必要な短い式や語句だけ引用してよい
- 最後に「このページで覚えること」を3つ出す
- 最後に確認問題を1つ出す

本:
{book_title}

ページ:
{page_start} 〜 {page_end}

ユーザーのメモ:
{summary_memo}

ユーザーの質問:
{question}
""".strip()


def generate_image_explanation(
    image_bytes: bytes,
    mime_type: str,
    book_title: str,
    page_start: int,
    page_end: int,
    summary_memo: str,
    question: str,
    detail: str = "high",
) -> str:
    client = get_openai_client()

    prompt = build_image_prompt(
        book_title=book_title,
        page_start=page_start,
        page_end=page_end,
        summary_memo=summary_memo,
        question=question,
    )

    image_url = image_bytes_to_data_url(image_bytes, mime_type)

    response = client.responses.create(
        model=OPENAI_MODEL,
        input=[
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": prompt},
                    {
                        "type": "input_image",
                        "image_url": image_url,
                        "detail": detail,
                    },
                ],
            }
        ],
    )

    return response.output_text


# =========================
# UI helpers
# =========================

def calc_days_since_last(today_value: date, last_date: Optional[date]) -> Optional[int]:
    if last_date is None:
        return None
    return (today_value - last_date).days


def show_last_interval(today_value: date):
    last_date = get_last_studied_date()
    days = calc_days_since_last(today_value, last_date)

    if last_date is None:
        st.info("まだ学習ログがありません。今日が最初の記録わん。")
        return

    if days == 0:
        st.success(f"前回の学習日: {last_date} / 今日も勉強してるわん。えらいわん。")
    elif days == 1:
        st.success(f"前回の学習日: {last_date} / 1日ぶりわん。いいペースわん。")
    else:
        st.warning(f"前回の学習日: {last_date} / {days}日ぶりわん。戻ってきてえらいわん。")


# =========================
# Main
# =========================

init_db()

st.title("📘 Bayes Study App")
st.caption("Peter Hoff のベイズ本を読むための、ページ記録・質問・AI解説ログわん。")

with st.sidebar:
    st.header("設定")
    st.write(f"DB: `{DB_PATH.name}`")
    st.write(f"Model: `{OPENAI_MODEL}`")

    if OPENAI_API_KEY:
        st.success("OPENAI_API_KEY 設定済み")
    else:
        st.error("OPENAI_API_KEY 未設定")

    st.divider()
    st.caption("画像はDBに保存しない設計です。保存するのはページ番号・メモ・質問・AI解説だけわん。")


tab_new, tab_logs, tab_detail = st.tabs(["新規ログ", "過去ログ", "ログ詳細"])


# =========================
# 新規ログ
# =========================

with tab_new:
    st.subheader("今日の学習を記録")

    studied_at_value = st.date_input("学習日", value=date.today())
    show_last_interval(studied_at_value)

    col1, col2, col3 = st.columns([2, 1, 1])

    with col1:
        book_title = st.text_input(
            "本のタイトル",
            value="Peter Hoff Bayesian Statistical Methods",
        )

    with col2:
        page_start = st.number_input("開始ページ", min_value=1, value=23, step=1)

    with col3:
        page_end = st.number_input("終了ページ", min_value=1, value=23, step=1)

    summary_memo = st.text_area(
        "自分メモ",
        value="",
        height=120,
        placeholder="例: 連続型確率変数、密度関数、正規分布のところがわからない",
    )

    question = st.text_area(
        "質問",
        value="このページを初学者向けに説明して。数式の意味を知りたい。",
        height=120,
    )

    understanding = st.slider("理解度", min_value=1, max_value=5, value=3)

    st.divider()

    st.subheader("画像入力")

    uploaded_image = st.file_uploader(
        "本のページ画像をアップロード",
        type=["png", "jpg", "jpeg", "webp"],
    )

    detail = st.selectbox(
        "画像の読み取り精度",
        options=["high", "auto", "low"],
        index=0,
        help="本のページや数式は high 推奨。料金を下げたいなら auto / low。",
    )

    image_bytes = None
    mime_type = None

    if uploaded_image is not None:
        image_bytes = uploaded_image.read()
        mime_type = uploaded_image.type or "image/jpeg"
        st.image(image_bytes, caption="アップロード画像", use_container_width=True)

    st.divider()

    col_generate_text, col_generate_image, col_save = st.columns(3)

    if "latest_ai_explanation" not in st.session_state:
        st.session_state.latest_ai_explanation = ""

    with col_generate_text:
        if st.button("テキストだけでAI解説", use_container_width=True):
            try:
                with st.spinner("AI解説を生成中..."):
                    st.session_state.latest_ai_explanation = generate_text_explanation(
                        book_title=book_title,
                        page_start=int(page_start),
                        page_end=int(page_end),
                        summary_memo=summary_memo,
                        question=question,
                    )
                st.success("テキスト解説を生成したわん。")
            except Exception as e:
                st.error(f"AI解説の生成に失敗しました: {e}")

    with col_generate_image:
        if st.button("画像からAI解説", use_container_width=True):
            if image_bytes is None:
                st.error("先に画像をアップロードしてね。")
            else:
                try:
                    with st.spinner("画像を読んでAI解説を生成中..."):
                        st.session_state.latest_ai_explanation = generate_image_explanation(
                            image_bytes=image_bytes,
                            mime_type=mime_type or "image/jpeg",
                            book_title=book_title,
                            page_start=int(page_start),
                            page_end=int(page_end),
                            summary_memo=summary_memo,
                            question=question,
                            detail=detail,
                        )
                    st.success("画像解説を生成したわん。")
                except Exception as e:
                    st.error(f"画像解説の生成に失敗しました: {e}")

    ai_explanation = st.text_area(
        "AI解説",
        value=st.session_state.latest_ai_explanation,
        height=360,
        placeholder="ここにAI解説が入ります。手で追記・修正してから保存してもOKわん。",
    )

    st.session_state.latest_ai_explanation = ai_explanation

    with col_save:
        if st.button("ログを保存", use_container_width=True):
            try:
                add_study_log(
                    book_title=book_title,
                    page_start=int(page_start),
                    page_end=int(page_end),
                    studied_at=studied_at_value.strftime("%Y-%m-%d"),
                    summary_memo=summary_memo,
                    question=question,
                    ai_explanation=ai_explanation,
                    understanding=int(understanding),
                )
                st.success("保存したわん。")
            except Exception as e:
                st.error(f"保存に失敗しました: {e}")


# =========================
# 過去ログ
# =========================

with tab_logs:
    st.subheader("過去ログ")

    df = load_logs()

    if df.empty:
        st.info("まだログがないわん。")
    else:
        df_show = df.copy()
        df_show["pages"] = df_show["page_start"].astype(str) + "〜" + df_show["page_end"].astype(str)
        df_show["memo_short"] = df_show["summary_memo"].fillna("").str.slice(0, 80)
        df_show["question_short"] = df_show["question"].fillna("").str.slice(0, 80)

        st.dataframe(
            df_show[
                [
                    "id",
                    "studied_at",
                    "book_title",
                    "pages",
                    "understanding",
                    "memo_short",
                    "question_short",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

        st.divider()

        st.subheader("学習間隔")

        df_chart = df.copy()
        df_chart["studied_at_dt"] = pd.to_datetime(df_chart["studied_at"])
        daily = (
            df_chart.groupby("studied_at_dt")
            .size()
            .reset_index(name="logs")
            .sort_values("studied_at_dt")
        )

        st.bar_chart(daily, x="studied_at_dt", y="logs")


# =========================
# ログ詳細
# =========================

with tab_detail:
    st.subheader("ログ詳細")

    df = load_logs()

    if df.empty:
        st.info("まだログがないわん。")
    else:
        selected_id = st.selectbox(
            "ログIDを選択",
            options=df["id"].tolist(),
        )

        log = get_log_by_id(int(selected_id))

        if log is None:
            st.error("ログが見つからないわん。")
        else:
            st.markdown(f"### {log['book_title']}")
            st.write(f"ページ: {log['page_start']}〜{log['page_end']}")
            st.write(f"学習日: {log['studied_at']}")
            st.write(f"理解度: {log['understanding']} / 5")

            st.divider()

            st.markdown("#### 自分メモ")
            st.write(log["summary_memo"] or "")

            st.markdown("#### 質問")
            st.write(log["question"] or "")

            st.markdown("#### AI解説")
            st.markdown(log["ai_explanation"] or "")