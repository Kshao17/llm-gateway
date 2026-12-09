from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="dummy-key"  
)

stream = client.chat.completions.create(
    model="openrouter/free",
    messages=[{"role": "user", "content": "Explain what semantic caching is in one sentence."}],
    stream=True,
)

for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
print()