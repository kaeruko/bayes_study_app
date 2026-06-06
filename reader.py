# reader.py
import base64
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

APP_DIR = Path(__file__).parent
IMAGE_PATH = APP_DIR / "i.jpg"

load_dotenv(APP_DIR / ".env", override=True)

api_key = os.getenv("OPENAI_API_KEY", "")
model = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

print("has key:", bool(api_key))
print("key prefix:", api_key[:12])
print("key suffix:", api_key[-6:])
print("model:", model)

if not api_key:
    raise RuntimeError("OPENAI_API_KEY が読めていません。.env を確認してね。")

client = OpenAI(api_key=api_key)


def image_to_data_url(path: Path) -> str:
    image_bytes = path.read_bytes()
    b64 = base64.b64encode(image_bytes).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"


prompt = """
あなたはベイズ統計の家庭教師です。
添付画像は統計・ベイズ統計の教科書の1ページです。

やってほしいこと:
1. このページで説明している内容を日本語で要約する
2. 数式を読み取れる範囲で LaTeX として抜き出す
3. 各数式の意味を初学者向けに説明する
4. OCRのように本文を全文転記しない
5. わかりにくいところは、直感 → 式 → 例 の順で説明する
6. 最後に「このページで覚えること」を3つ出す

注意:
- 本文の長い丸写しはしない
- 数式や短い語句だけ必要最小限で引用する
- 画像が不鮮明な部分は、推測だと明記する
""".strip()

response = client.responses.create(
    model=model,
    input=[
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": prompt},
                {
                    "type": "input_image",
                    "image_url": image_to_data_url(IMAGE_PATH),
                    "detail": "high",
                },
            ],
        }
    ],
)

import html
import markdown

output = response.output_text

import re
import markdown


def normalize_math_for_mathjax(text: str) -> str:
    """
    Markdown が \\[ \\] や \\( \\) のバックスラッシュを消す前に、
    MathJax が確実に読める $$ ... $$ / $ ... $ へ変換する。
    """
    text = text.replace("\\[", "$$")
    text = text.replace("\\]", "$$")
    text = text.replace("\\(", "$")
    text = text.replace("\\)", "$")

    # OpenAI出力がたまに [ ... ] だけになっている場合の救済
    # 行単位で単独の [ と ] を $$ に変える
    text = re.sub(r"(?m)^\s*\[\s*$", "$$", text)
    text = re.sub(r"(?m)^\s*\]\s*$", "$$", text)

    return text


output = response.output_text
output_for_preview = normalize_math_for_mathjax(output)

print(output)

body_html = markdown.markdown(
    output_for_preview,
    extensions=["extra", "nl2br", "sane_lists"],
)

preview_html = f"""
<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Bayes Study Preview</title>

  <script>
    window.MathJax = {{
      tex: {{
        inlineMath: [['$', '$']],
        displayMath: [['$$', '$$']],
        processEscapes: true
      }},
      svg: {{
        fontCache: 'global'
      }}
    }};
  </script>

  <script
    src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js"
    async>
  </script>

  <style>
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Hiragino Sans",
        "Yu Gothic", sans-serif;
      line-height: 1.8;
      max-width: 900px;
      margin: 40px auto;
      padding: 0 24px;
      color: #222;
      font-size: 18px;
    }}

    h1, h2, h3 {{
      margin-top: 1.6em;
      border-bottom: 1px solid #ddd;
      padding-bottom: 0.2em;
    }}

    p, li {{
      font-size: 18px;
    }}

    code {{
      background: #f2f2f2;
      padding: 2px 4px;
      border-radius: 4px;
    }}

    pre {{
      background: #f6f6f6;
      padding: 16px;
      border-radius: 8px;
      overflow-x: auto;
    }}

    mjx-container[display="true"] {{
      margin: 1.2em 0;
      overflow-x: auto;
      overflow-y: hidden;
    }}
  </style>
</head>
<body>
{body_html}
</body>
</html>
"""

preview_path = APP_DIR / "preview.html"
preview_path.write_text(preview_html, encoding="utf-8")

print(f"preview saved: {preview_path}")