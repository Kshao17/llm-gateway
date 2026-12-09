import os
import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse

load_dotenv()

app = FastAPI(title="Mini LLM Gateway")

UPSTREAM_URL = f"{os.getenv('UPSTREAM_BASE_URL')}/chat/completions"
API_KEY = os.getenv("UPSTREAM_API_KEY")

@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    body = await request.json()
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }
    is_stream = body.get("stream", False)

    if is_stream:
        async def event_generator():
            async with httpx.AsyncClient(timeout=60.0) as client:
                async with client.stream("POST", UPSTREAM_URL, json=body, headers=headers) as resp:
                    if resp.status_code != 200:
                        error_text = await resp.aread()
                        yield f"data: {error_text.decode()}\n\n"
                        return
                    async for chunk in resp.aiter_bytes():
                        yield chunk

        return StreamingResponse(event_generator(), media_type="text/event-stream")

    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(UPSTREAM_URL, json=body, headers=headers)
        if resp.status_code != 200:
            raise HTTPException(status_code=resp.status_code, detail=resp.text)
        return JSONResponse(content=resp.json())