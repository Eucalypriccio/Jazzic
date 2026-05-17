from openai import OpenAI
import os

client = OpenAI(
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)

PROMPT = """
    You are a professional music caption and lyrics writer. Generate one **detailed** caption for a jazz-centered track.
    Try to be creative in deciding the jazz style, it is not necessary to always generate traditional jazz style.
    You may blend secondary styles such as R&B, bossa nova, etc. but jazz must remain the core style.
    The caption must describe the full song structure (intro, verse, chorus ,bridge, outro, etc.) and the overall sonic character and instrumentation.
    The caption must explicitly state BPM, keyscale, timesignature, and language (Chinese, English, or mixed) in the text.
    Return only plain text. Do not wrap the text in code fences.
"""


messages = [{"role": "user", "content": PROMPT}]

completion = client.chat.completions.create(
    model="deepseek-v4-pro",
    messages=messages,
    extra_body={"enable_thinking": True},
    stream=True,
    stream_options={
        "include_usage": True
    },
)

reasoning_content = ""
answer_content = ""
is_answering = False
print("\n" + "=" * 20 + "思考过程" + "=" * 20 + "\n")

for chunk in completion:
    if not chunk.choices:
        print("\nUsage:")
        print(chunk.usage)
        continue

    delta = chunk.choices[0].delta
    
    if hasattr(delta, "reasoning_content") and delta.reasoning_content is not None:
        if not is_answering:
            print(delta.reasoning_content, end="", flush=True)
        reasoning_content += delta.reasoning_content

    if hasattr(delta, "content") and delta.content:
        if not is_answering:
            print("\n" + "=" * 20 + "完整回复" + "=" * 20 + "\n")
            is_answering = True
        print(delta.content, end="", flush=True)
        answer_content += delta.content