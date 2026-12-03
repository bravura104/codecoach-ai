"""FastAPI inference server for the fine-tuned CodeCoach model.

Supports either:
- A merged standalone checkpoint (`--model-path outputs/starcoder2-codecoach-merged`), or
- The base model + LoRA adapter directly (`--model-path <base>` + `--adapter-path <adapter dir>`)

Run:
    uvicorn codecoach.inference.serve:app --host 0.0.0.0 --port 8000

Configure the model via environment variables (see `Settings` below) since
uvicorn imports this module directly.
"""
from __future__ import annotations

import html
import json
import os
import threading
from typing import Literal

import torch
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, StreamingResponse
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

from codecoach.data.prompt_template import SUPPORTED_LANGUAGES, format_prompt
from codecoach.inference import auth
from codecoach.inference.poetry import check_poem

MODEL_PATH = os.environ.get("CODECOACH_MODEL_PATH", "outputs/starcoder2-codecoach-merged")
ADAPTER_PATH = os.environ.get("CODECOACH_ADAPTER_PATH", "")

app = FastAPI(title="CodeCoach AI", description="Multi-language coding assistant")

_tokenizer = None
_model = None
_generate_lock = threading.Lock()


def _load_model():
    global _tokenizer, _model
    if _model is not None:
        return
    _tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    _model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, torch_dtype=torch.bfloat16)
    if ADAPTER_PATH:
        from peft import PeftModel

        _model = PeftModel.from_pretrained(_model, ADAPTER_PATH)
    _model.eval()


class GenerateRequest(BaseModel):
    language: str
    instruction: str
    context: str = ""
    max_new_tokens: int = 256
    temperature: float = 0.2


class GenerateResponse(BaseModel):
    language: str
    code: str


class LiteratureRequest(BaseModel):
    task: Literal["han_viet", "tho_luc_bat", "tho_duong_luat"]
    text: str = Field(min_length=1, max_length=4000)


class PoetryCheckRequest(BaseModel):
    form: Literal["luc_bat", "that_ngon_bat_cu"]
    text: str = Field(min_length=1, max_length=8000)


LITERATURE_INSTRUCTIONS = {
    "han_viet": "Chuyển cách diễn đạt sang từ Hán Việt phù hợp, giữ nghĩa; chỉ viết kết quả.",
    "tho_luc_bat": "Sáng tác thơ lục bát bằng tiếng Việt theo chủ đề; chỉ viết các câu thơ, mỗi câu một dòng.",
    "tho_duong_luat": "Sáng tác thơ thất ngôn bát cú Đường luật bằng tiếng Việt theo chủ đề; chỉ viết tám câu thơ, mỗi câu một dòng.",
}


@app.on_event("startup")
def _startup() -> None:
    auth.init_db()
    _load_model()


class RegisterRequest(BaseModel):
    email: str
    password: str
    name: str


class LoginRequest(BaseModel):
    email: str
    password: str


def optional_user(request: Request) -> dict | None:
    return auth.user_for_token(request.cookies.get(auth.COOKIE_NAME))


def current_user(user: dict | None = Depends(optional_user)) -> dict:
    if user is None:
        raise HTTPException(status_code=401, detail="Not signed in")
    return user


def _session_response(user: dict, status_code: int = 200) -> JSONResponse:
    resp = JSONResponse({"user": user}, status_code=status_code)
    resp.set_cookie(
        auth.COOKIE_NAME,
        auth.create_session(user["id"]),
        max_age=auth.SESSION_TTL_SECONDS,
        httponly=True,
        samesite="lax",
        secure=os.environ.get("CODECOACH_COOKIE_SECURE") == "1",
    )
    return resp


def _auth_error(exc: auth.AuthError) -> JSONResponse:
    return JSONResponse({"detail": exc.message}, status_code=exc.status)


@app.post("/api/register")
def api_register(req: RegisterRequest):
    try:
        user = auth.register(req.email, req.password, req.name)
    except auth.AuthError as exc:
        return _auth_error(exc)
    return _session_response(user, 201)


@app.post("/api/login")
def api_login(req: LoginRequest):
    try:
        user = auth.authenticate(req.email, req.password)
    except auth.AuthError as exc:
        return _auth_error(exc)
    return _session_response(user)


@app.post("/api/logout")
def api_logout(request: Request):
    auth.delete_session(request.cookies.get(auth.COOKIE_NAME))
    resp = JSONResponse({"ok": True})
    resp.delete_cookie(auth.COOKIE_NAME)
    return resp


@app.get("/api/me")
def api_me(user: dict = Depends(current_user)):
    return {"user": user}


def _auth_page(mode: str) -> str:
    is_register = mode == "register"
    title = "Create account" if is_register else "Sign in"
    name_field = (
        '<label>Name<input name="name" autocomplete="name" required maxlength="80"></label>'
        if is_register else ""
    )
    pw_auto = "new-password" if is_register else "current-password"
    switch = (
        'Already have an account? <a href="/login">Sign in</a>'
        if is_register else 'New here? <a href="/register">Create an account</a>'
    )
    return f"""
    <html>
    <head><title>CodeCoach AI - {title}</title>
    <style>
      body {{ font-family: sans-serif; max-width: 380px; margin: 4rem auto; }}
      label {{ display: block; margin-bottom: 1rem; }}
      input {{ display: block; width: 100%; padding: .5rem; box-sizing: border-box; }}
      #msg {{ color: #b00020; min-height: 1.5em; }}
    </style></head>
    <body>
      <h1>CodeCoach AI</h1>
      <h2>{title}</h2>
      <form id="f">
        {name_field}
        <label>Email<input name="email" type="email" autocomplete="email" required></label>
        <label>Password<input name="password" type="password" autocomplete="{pw_auto}" required minlength="{8 if is_register else 1}"></label>
        <p id="msg"></p>
        <button type="submit">{title}</button>
      </form>
      <p>{switch}</p>
      <script>
      document.getElementById('f').addEventListener('submit', async (e) => {{
        e.preventDefault();
        const msg = document.getElementById('msg');
        const btn = e.target.querySelector('button');
        msg.textContent = '';
        btn.disabled = true;
        const body = Object.fromEntries(new FormData(e.target));
        try {{
          const res = await fetch('/api/{mode}', {{
            method: 'POST',
            headers: {{'Content-Type': 'application/json'}},
            body: JSON.stringify(body)
          }});
          const data = await res.json();
          if (res.ok) {{ window.location = '/'; return; }}
          msg.textContent = typeof data.detail === 'string' ? data.detail : 'Please check your input.';
        }} catch (err) {{
          msg.textContent = 'Request failed: ' + err;
        }}
        btn.disabled = false;
      }});
      </script>
    </body>
    </html>
    """


@app.get("/login", response_class=HTMLResponse)
def login_page(user: dict | None = Depends(optional_user)):
    return RedirectResponse("/") if user else HTMLResponse(_auth_page("login"))


@app.get("/register", response_class=HTMLResponse)
def register_page(user: dict | None = Depends(optional_user)):
    return RedirectResponse("/") if user else HTMLResponse(_auth_page("register"))


@app.get("/", response_class=HTMLResponse)
def root(user: dict | None = Depends(optional_user)):
    """Browser-friendly landing page with a live test form (requires sign-in)."""
    if user is None:
        return RedirectResponse("/login")
    safe_name = html.escape(user["name"])
    options = "".join(f'<option value="{lang}">{lang}</option>' for lang in SUPPORTED_LANGUAGES)
    return f"""
    <html>
    <head><title>CodeCoach AI</title></head>
    <body style="font-family: sans-serif; max-width: 700px; margin: 2rem auto;">
        <h1>CodeCoach AI</h1>
        <p>Signed in as <b>{safe_name}</b> <button id="logout" type="button">Sign out</button></p>
        <p>Model: <code>{MODEL_PATH}</code>{' + adapter: <code>' + ADAPTER_PATH + '</code>' if ADAPTER_PATH else ''}</p>
        <p>API docs: <a href="/docs">/docs</a> &middot; Languages: <a href="/languages">/languages</a></p>
        <form id="f">
            <label>Language: <select name="language">{options}</select></label><br><br>
            <label>Instruction:<br><textarea name="instruction" rows="3" style="width:100%"></textarea></label><br><br>
            <button type="submit">Generate</button>
        </form>
        <p id="status" style="font-weight:bold; color:#555;">Status: idle</p>
        <pre id="out" style="background:#f4f4f4; padding:1rem; white-space:pre-wrap;"></pre>
        <h2>Tiếng Việt và thơ</h2>
        <p>Thử nghiệm: kết quả Hán Việt cần kiểm tra nghĩa; phần kiểm thơ chỉ kiểm số tiếng và thanh ở vị trí chính, không chứng nhận đúng toàn bộ luật.</p>
        <form id="literature">
            <label>Chức năng:
                <select name="task">
                    <option value="han_viet">Chuyển sang cách diễn đạt Hán Việt</option>
                    <option value="tho_luc_bat">Sáng tác lục bát</option>
                    <option value="tho_duong_luat">Sáng tác thất ngôn bát cú</option>
                </select>
            </label><br><br>
            <label>Nội dung hoặc chủ đề:<br><textarea name="text" required maxlength="4000" rows="3" style="width:100%"></textarea></label><br><br>
            <button type="submit">Thực hiện</button>
        </form>
        <p id="literature-status" role="status"></p>
        <pre id="literature-out" style="background:#f4f4f4; padding:1rem; white-space:pre-wrap;"></pre>
        <pre id="literature-check" style="white-space:pre-wrap;"></pre>
        <script>
        const ICONS = {{idle: '⚪', analyzing: '🔍', thinking: '🤔', working: '⚙️', finished: '✅', error: '❌'}};
        const statusEl = document.getElementById('status');
        document.getElementById('logout').addEventListener('click', async () => {{
            await fetch('/api/logout', {{method: 'POST'}});
            window.location = '/login';
        }});
        function setStatus(state, message) {{
            statusEl.textContent = `${{ICONS[state] || ''}} ${{message}}`;
        }}
        document.getElementById('literature').addEventListener('submit', async (e) => {{
            e.preventDefault();
            const form = e.target, button = form.querySelector('button');
            const status = document.getElementById('literature-status');
            const out = document.getElementById('literature-out');
            const check = document.getElementById('literature-check');
            const data = Object.fromEntries(new FormData(form));
            button.disabled = true;
            out.textContent = '';
            check.textContent = '';
            status.textContent = 'Đang tạo nội dung...';
            try {{
                const res = await fetch('/api/literature/generate', {{
                    method: 'POST', headers: {{'Content-Type': 'application/json'}},
                    body: JSON.stringify(data)
                }});
                if (res.status === 401) {{ window.location = '/login'; return; }}
                const result = await res.json();
                if (!res.ok) throw new Error(typeof result.detail === 'string' ? result.detail : 'Yêu cầu không hợp lệ.');
                out.textContent = result.text;
                if (result.check) {{
                    const c = result.check;
                    check.textContent = (c.tone_and_length_pass ? 'Các kiểm tra số tiếng và thanh đã đạt.' : 'Phát hiện lỗi:\\n' + c.errors.join('\\n')) + '\\n' + c.limitations;
                }}
                status.textContent = 'Hoàn thành. Kết quả cần được thẩm định.';
            }} catch (err) {{
                status.textContent = 'Không thực hiện được: ' + err.message;
            }} finally {{
                button.disabled = false;
            }}
        }});
        document.getElementById('f').addEventListener('submit', async (e) => {{
            e.preventDefault();
            const fd = new FormData(e.target);
            const out = document.getElementById('out');
            const btn = e.target.querySelector('button');
            const started = performance.now();
            const elapsed = () => ((performance.now() - started) / 1000).toFixed(1) + 's';
            out.textContent = '';
            btn.disabled = true;
            setStatus('analyzing', 'Analyzing your request...');
            try {{
                const res = await fetch('/generate/stream', {{
                    method: 'POST',
                    headers: {{'Content-Type': 'application/json'}},
                    body: JSON.stringify({{
                        language: fd.get('language'),
                        instruction: fd.get('instruction'),
                        max_new_tokens: 150
                    }})
                }});
                if (res.status === 401) {{ window.location = '/login'; return; }}
                const reader = res.body.getReader();
                const decoder = new TextDecoder();
                let buf = '';
                while (true) {{
                    const {{done, value}} = await reader.read();
                    if (done) break;
                    buf += decoder.decode(value, {{stream: true}});
                    let nl;
                    while ((nl = buf.indexOf('\\n')) >= 0) {{
                        const line = buf.slice(0, nl).trim();
                        buf = buf.slice(nl + 1);
                        if (!line) continue;
                        const ev = JSON.parse(line);
                        if (ev.text !== undefined) out.textContent += ev.text;
                        const extra = ev.tokens ? ` (${{ev.tokens}} tokens)` : '';
                        setStatus(ev.status, `${{ev.message}}${{extra}} - ${{elapsed()}}`);
                    }}
                }}
            }} catch (err) {{
                setStatus('error', 'Request failed: ' + err);
            }} finally {{
                btn.disabled = false;
            }}
        }});
        </script>
    </body>
    </html>
    """


@app.get("/languages")
def languages() -> list[str]:
    return SUPPORTED_LANGUAGES


@app.post("/api/literature/check")
def literature_check(req: PoetryCheckRequest, user: dict = Depends(current_user)) -> dict:
    if not req.text.strip():
        raise HTTPException(status_code=422, detail="Vui lòng nhập bài thơ.")
    return check_poem(req.text, req.form)


@app.post("/api/literature/generate")
def literature_generate(req: LiteratureRequest, user: dict = Depends(current_user)) -> dict:
    if os.environ.get("CODECOACH_LITERATURE_ENABLED") != "1":
        raise HTTPException(
            status_code=503,
            detail="Chức năng chưa được bật. Cần cấu hình mô hình văn học và đặt CODECOACH_LITERATURE_ENABLED=1.",
        )
    if not req.text.strip():
        raise HTTPException(status_code=422, detail="Vui lòng nhập nội dung hoặc chủ đề.")
    prompt = format_prompt(req.task, LITERATURE_INSTRUCTIONS[req.task], req.text)
    inputs = _tokenizer(prompt, return_tensors="pt").to(_model.device)
    with _generate_lock, torch.no_grad():
        output = _model.generate(
            **inputs, max_new_tokens=384, do_sample=False, pad_token_id=_tokenizer.eos_token_id
        )
    text = _tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    if not text:
        raise HTTPException(status_code=502, detail="Mô hình không tạo được nội dung.")
    form = {"tho_luc_bat": "luc_bat", "tho_duong_luat": "that_ngon_bat_cu"}.get(req.task)
    return {"text": text, "check": check_poem(text, form) if form else None}


@app.post("/generate/stream")
def generate_stream(req: GenerateRequest, user: dict = Depends(current_user)) -> StreamingResponse:
    """Stream newline-delimited JSON events: analyzing -> thinking -> working -> finished."""

    def event(status: str, message: str, **extra) -> str:
        return json.dumps({"status": status, "message": message, **extra}, ensure_ascii=False) + "\n"

    def run():
        if req.language not in SUPPORTED_LANGUAGES:
            yield event("error", f"Unsupported language '{req.language}'")
            return
        try:
            yield event("analyzing", "Analyzing request and building prompt")
            prompt = format_prompt(req.language, req.instruction, req.context)
            inputs = _tokenizer(prompt, return_tensors="pt")
            n_prompt = int(inputs["input_ids"].shape[1])

            yield event("thinking", f"Thinking ({n_prompt} prompt tokens)")
            streamer = TextIteratorStreamer(_tokenizer, skip_prompt=True, skip_special_tokens=True)
            errors: list[Exception] = []

            def target():
                try:
                    with _generate_lock, torch.no_grad():
                        _model.generate(
                            **inputs,
                            streamer=streamer,
                            max_new_tokens=req.max_new_tokens,
                            do_sample=req.temperature > 0,
                            temperature=max(req.temperature, 1e-5),
                            pad_token_id=_tokenizer.eos_token_id,
                        )
                except Exception as exc:  # surfaced to the client below
                    errors.append(exc)
                    streamer.end()

            thread = threading.Thread(target=target, daemon=True)
            thread.start()

            chunks = 0
            for text in streamer:
                chunks += 1
                yield event("working", "Writing code", text=text, tokens=chunks)
            thread.join()
            if errors:
                yield event("error", f"Generation failed: {errors[0]}")
                return
            yield event("finished", "Finished", tokens=chunks)
        except Exception as exc:
            yield event("error", f"Failed: {exc}")

    return StreamingResponse(run(), media_type="application/x-ndjson")


@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest, user: dict = Depends(current_user)) -> GenerateResponse:
    if req.language not in SUPPORTED_LANGUAGES:
        raise ValueError(f"Unsupported language '{req.language}'. Supported: {SUPPORTED_LANGUAGES}")

    prompt = format_prompt(req.language, req.instruction, req.context)
    inputs = _tokenizer(prompt, return_tensors="pt")

    with torch.no_grad():
        output_ids = _model.generate(
            **inputs,
            max_new_tokens=req.max_new_tokens,
            do_sample=req.temperature > 0,
            temperature=max(req.temperature, 1e-5),
            pad_token_id=_tokenizer.eos_token_id,
        )

    generated = _tokenizer.decode(
        output_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
    )
    return GenerateResponse(language=req.language, code=generated.strip())
