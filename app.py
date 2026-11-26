"""
Clipper - generador de clips para Facebook
Pega un link (video o directo) -> transcribe -> elige las mejores partes
-> corta clips en HD con subtitulos quemados + caption listo para publicar.

Directos: se graban en bloques (ej. cada 15 min) y cada bloque se procesa apenas
termina, asi que los clips van apareciendo mientras el directo sigue en vivo.
"""
import json
import os

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import queue
import re
import shutil
import subprocess
import threading
import time
import traceback
import uuid
from collections import Counter
from pathlib import Path

import requests
import yt_dlp
from flask import Flask, jsonify, request, send_from_directory

BASE = Path(__file__).parent
WORK = BASE / "workspace"
WORK.mkdir(exist_ok=True)

app = Flask(__name__, static_folder=str(BASE / "static"))
JOBS = {}
_MODELS = {}

KEYWORDS = [
    "secreto", "increíble", "nunca", "siempre", "error", "importante", "gratis",
    "dinero", "ojo", "cuidado", "mira", "verdad", "mentira", "gané", "perdí",
    "secret", "amazing", "never", "always", "mistake", "important", "free",
    "money", "truth", "wow", "crazy", "insane",
]


# ----------------------------------------------------------------- utilidades
def new_job():
    # Todas las claves se crean aqui para no modificar el diccionario mientras se envia a la web.
    return {"status": "running", "progress": 0, "message": "Iniciando…", "clips": [],
            "error": None, "warning": None, "note": None, "method": None,
            "live": False, "stop": False, "chunks_done": 0, "queued": 0, "format": "vertical"}


def set_progress(job, pct, msg):
    job["progress"] = pct
    job["message"] = msg


def ts(t):
    t = max(t, 0)
    return f"{int(t // 3600)}:{int(t % 3600 // 60):02d}:{t % 60:05.2f}"


def base_opts():
    o = {"quiet": True, "noplaylist": True}
    cookies = BASE / "cookies.txt"
    if cookies.exists():
        o["cookiefile"] = str(cookies)
    return o


def probe(url):
    with yt_dlp.YoutubeDL(base_opts()) as y:
        return y.extract_info(url, download=False)


def is_live(info):
    return bool(info.get("is_live")) or info.get("live_status") == "is_live"


# ------------------------------------------------------------------- descarga
def download_video(url, outdir, job):
    def hook(d):
        if d.get("status") == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            if total:
                set_progress(job, int(d.get("downloaded_bytes", 0) / total * 28),
                             "Descargando video…")

    opts = base_opts()
    opts.update({
        "format": "bv*[height<=1080]+ba/b[height<=1080]/b",
        "merge_output_format": "mp4",
        "outtmpl": str(outdir / "source.%(ext)s"),
        "progress_hooks": [hook],
    })
    with yt_dlp.YoutubeDL(opts) as y:
        y.download([url])

    files = [p for p in outdir.glob("source.*") if p.suffix not in (".part", ".ytdl")]
    if not files:
        raise RuntimeError("No se pudo descargar el video.")
    return files[0]


# -------------------------------------------------------------- transcripcion
def load_audio(video):
    """Extrae el audio con ffmpeg (16 kHz, mono) sin depender de PyAV."""
    import numpy as np

    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(video),
           "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError("ffmpeg no pudo extraer el audio: "
                           + r.stderr.decode(errors="ignore")[-300:])
    audio = np.frombuffer(r.stdout, dtype=np.float32)
    if audio.size == 0:
        raise RuntimeError("El video no tiene pista de audio.")
    return audio


def transcribe(video, model_size, language, job):
    from faster_whisper import WhisperModel  # import tardio: arranque rapido
    import numpy as np

    if model_size not in _MODELS:
        set_progress(job, 30, "Cargando modelo de transcripción (la 1ª vez descarga)…")
        _MODELS[model_size] = WhisperModel(model_size, device="cpu", compute_type="int8")
    model = _MODELS[model_size]

    set_progress(job, 31, "Extrayendo audio…")
    audio = load_audio(video)

    segments, info = model.transcribe(
        audio, language=language or None, word_timestamps=True, vad_filter=True)
    total = info.duration or 1
    segs = []
    for s in segments:
        words = [{"w": w.word.strip(), "s": w.start, "e": w.end}
                 for w in (s.words or []) if w.word.strip()]
        chunk = audio[int(s.start * 16000):int(s.end * 16000)]
        rms = float(np.sqrt(np.mean(chunk ** 2))) if chunk.size else 0.0
        segs.append({"start": s.start, "end": s.end, "text": s.text.strip(),
                     "words": words, "rms": rms})
        set_progress(job, 30 + int(min(s.end / total, 1) * 35), "Transcribiendo audio…")

    # energia relativa (0..1.5): detecta risas, gritos, reacciones, emocion
    if segs:
        ref = float(np.percentile([x["rms"] for x in segs], 90)) or 1e-9
        for x in segs:
            x["energy"] = min(x["rms"] / ref, 1.5)
    return segs, total


# ---------------------------------------------------------- elegir los clips
def best_sentence(text):
    """Sin IA: elige la frase mas llamativa del clip en vez de la primera."""
    sents = [x.strip() for x in re.split(r"(?<=[.?!])\s+", text.strip()) if x.strip()]
    if not sents:
        return text.strip()[:140]

    def sc(x):
        low = x.lower()
        v = 2 if 25 <= len(x) <= 120 else (-2 if len(x) < 25 else 0)
        return v + ("?" in x) + ("!" in x) + sum(k in low for k in KEYWORDS) + bool(re.search(r"\d", x))

    return max(sents[:12], key=sc)[:140]


def make_caption(text):
    sentence = best_sentence(text)
    words = [w.lower() for w in re.findall(r"[A-Za-zÁÉÍÓÚáéíóúñÑ]{6,}", text)]
    tags = ["#" + w for w, _ in Counter(words).most_common(3)] + ["#reels"]
    return sentence + "\nY tú, ¿qué opinas? Cuéntame en los comentarios 👇", tags


FILLER_START = ("y ", "pero ", "porque ", "entonces ", "o sea ", "and ", "but ", "so ", "because ")


def heuristic_pick(segs, n, min_s, max_s):
    """Metodo sin IA: densidad de habla + energia de audio + ganchos + duracion ideal."""
    target = min(max(45, min_s), max_s)
    cands = []
    for i in range(len(segs)):
        start = segs[i]["start"]
        first = segs[i]["text"].lower()
        hook = 1.0 if ("?" in first or "!" in first or re.search(r"\d", first)
                       or any(k in first for k in KEYWORDS)) else 0.0
        pen = 1.0 if first.startswith(FILLER_START) else 0.0
        words = hits = 0
        en = 0.0
        for j in range(i, len(segs)):
            dur = segs[j]["end"] - start
            if dur > max_s:
                break
            txt = segs[j]["text"]
            low = txt.lower()
            words += len(txt.split())
            hits += txt.count("?") + txt.count("!") + sum(k in low for k in KEYWORDS)
            en += segs[j].get("energy", 0.5) * (segs[j]["end"] - segs[j]["start"])
            if dur >= min_s:
                score = (words / dur + hits / dur * 8 + (en / dur) * 1.5
                         + hook * 0.8 - pen - abs(dur - target) / target * 0.8)
                cands.append((score, start, segs[j]["end"], i, j))
    cands.sort(reverse=True)
    chosen = []
    for score, s, e, i, j in cands:
        if all(e <= c["start"] or s >= c["end"] for c in chosen):
            text = " ".join(x["text"] for x in segs[i:j + 1])
            caption, tags = make_caption(text)
            chosen.append({"start": s, "end": e, "title": caption.split("\n")[0][:70], "caption": caption,
                           "hashtags": tags, "reason": ""})
        if len(chosen) >= n:
            break
    if not chosen and segs:
        s = segs[0]["start"]
        e = min(segs[-1]["end"], s + max_s)
        if e - s >= 5:
            text = " ".join(x["text"] for x in segs)
            caption, tags = make_caption(text)
            chosen.append({"start": s, "end": e, "title": caption.split("\n")[0][:70], "caption": caption,
                           "hashtags": tags, "reason": ""})
    return chosen  # el mejor primero


def _gemini_call(prompt, key):
    """Llama a Gemini con reintentos y varios modelos de respaldo (503/429/errores de red)."""
    models = [m for m in (os.getenv("GEMINI_MODEL"), "gemini-2.5-flash", "gemini-flash-latest",
                          "gemini-2.5-flash-lite", "gemini-flash-lite-latest") if m]
    models = list(dict.fromkeys(models))
    waits = [3, 8, 15]  # segundos de espera entre reintentos por modelo
    last = "Gemini no respondió"
    for m in models:
        for attempt in range(len(waits) + 1):
            try:
                r = requests.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent",
                    headers={"x-goog-api-key": key},
                    json={"contents": [{"parts": [{"text": prompt}]}],
                          "generationConfig": {"responseMimeType": "application/json",
                                               "temperature": 0.7}},
                    timeout=240)
            except requests.exceptions.RequestException as e:
                last = f"error de conexión con Gemini ({type(e).__name__})"
                if attempt < len(waits):
                    time.sleep(waits[attempt])
                    continue
                break
            if r.status_code == 200:
                try:
                    text = r.json()["candidates"][0]["content"]["parts"][0]["text"]
                    text = re.sub(r"^```(?:json)?|```$", "", text.strip()).strip()
                    data = json.loads(text)
                except (KeyError, IndexError, ValueError):
                    last = f"{m} devolvió una respuesta inválida"
                    break  # probar el siguiente modelo
                if isinstance(data, dict):
                    data = next((v for v in data.values() if isinstance(v, list)), [])
                return data
            if r.status_code == 404:  # modelo retirado o con otro nombre
                last = f"modelo {m} no disponible"
                break
            if r.status_code in (429, 500, 502, 503, 504):  # saturado o limite: reintentar
                last = f"Gemini respondió {r.status_code} (saturado o límite de uso)"
                if attempt < len(waits):
                    time.sleep(waits[attempt])
                    continue
                break
            # 400/401/403: clave invalida u otro error que no se arregla reintentando
            raise RuntimeError(f"Gemini respondió {r.status_code}: {r.text[:200]}")
    raise RuntimeError(last)


def gemini_pick(segs, n, min_s, max_s, title="", context="", style="", key=None):
    key = key or os.getenv("GEMINI_API_KEY")
    transcript = "\n".join(
        f"[{s['start']:.1f}-{s['end']:.1f}]{' 🔊' if s.get('energy', 0) >= 0.9 else ''} {s['text']}"
        for s in segs)[:300000]
    k = min(n * 2, 20)
    prompt = f"""Eres un editor experto en Reels virales de Facebook. Recibes el transcript de un video o directo, con tiempos en segundos. El símbolo 🔊 marca momentos de volumen/energía alta (risas, gritos, reacciones fuertes).

Título del video: {title or '(sin título)'}
Contexto del creador: {context or '(ninguno)'}
Estilo de caption deseado: {style or 'el que mejor encaje con el contenido'}

TAREA: elige {k} momentos candidatos con el MAYOR potencial viral, ordenados del mejor al peor.

Criterios para elegir cada momento:
1. Gancho en los primeros 3 segundos: arranca con algo que dé curiosidad, emoción, polémica o una promesa.
2. Autocontenido: se entiende sin haber visto el resto del video.
3. Arco completo: inicio, desarrollo y un remate o final satisfactorio. Nunca cortes a mitad de idea.
4. Prioriza picos emocionales: humor, sorpresa, conflicto, historias, consejos concretos, revelaciones.
5. Evita saludos, introducciones, relleno, anuncios o patrocinios, y despedidas.
6. Empieza donde arranca la idea (incluye la frase que plantea el tema) y termina justo después del remate. No empieces con muletillas ni a mitad de frase.
7. Duración entre {min_s} y {max_s} segundos (ideal 30-60 s salvo que la historia necesite más).
8. Los momentos no pueden solaparse. Usa tiempos que existan en el transcript y empieza/termina en límites de frase.
9. Sé exigente y honesto con el puntaje: el mejor momento recibe 9-10, y los demás bajan según su calidad real (un momento flojo merece menos de 6). No pongas el mismo puntaje a todos.

Para cada momento escribe:
- "title": título corto y atractivo.
- "caption": máximo 2 líneas. La primera línea es un gancho que haga detenerse a la gente; la segunda invita a comentar, compartir o seguir. Máximo 2 emojis. No inventes datos que no estén en el transcript. Escríbelo en el mismo idioma del transcript.
- "hashtags": lista de 3 a 5, mezcla de nicho y generales.
- "score": número del 1 al 10 (potencial viral real, usa toda la escala).
- "reason": una frase corta (en español) de por qué este momento funciona.

Responde SOLO un JSON: lista de objetos con las claves "start", "end", "title", "caption", "hashtags", "score", "reason".

TRANSCRIPT:
{transcript}"""
    data = _gemini_call(prompt, key)

    out = []
    ordered = sorted(data, key=lambda x: -float(x.get("score", 0) or 0))
    for c in ordered:
        try:
            cs, ce = float(c["start"]), float(c["end"])
        except (KeyError, TypeError, ValueError):
            continue
        s = min(segs, key=lambda x: abs(x["start"] - cs))["start"]
        valid = [x["end"] for x in segs if x["end"] > s and x["end"] - s <= max_s]
        if not valid:
            continue
        e = min(valid, key=lambda x: abs(x - ce))
        if e - s < min_s * 0.8 or any(not (e <= o["start"] or s >= o["end"]) for o in out):
            continue
        tags = [t if t.startswith("#") else "#" + t
                for t in (c.get("hashtags") or []) if isinstance(t, str)]
        caption = str(c.get("caption", "")).strip()
        if not caption:
            text = " ".join(x["text"] for x in segs if s <= x["start"] < e)
            caption, tags = make_caption(text)
        out.append({"start": s, "end": e, "title": str(c.get("title", ""))[:90],
                    "caption": caption, "hashtags": tags,
                    "reason": str(c.get("reason", ""))[:160],
                    "score": float(c.get("score", 0) or 0)})
        if len(out) >= n:
            break
    return out  # el mejor primero


def refine_captions(clips, segs, title, context, style, key):
    """Segunda pasada: la IA ve el texto EXACTO de cada clip ya recortado y escribe el caption."""
    items = []
    for i, c in enumerate(clips):
        text = " ".join(x["text"] for x in segs if x["end"] > c["start"] and x["start"] < c["end"])[:3500]
        before = " ".join(x["text"] for x in segs if x["end"] <= c["start"])[-400:]
        items.append({"id": i, "duracion_seg": round(c["end"] - c["start"]),
                      "contexto_previo": before, "texto_del_clip": text})
    prompt = f"""Eres un copywriter experto en redes sociales. Para cada clip te doy el TEXTO EXACTO que se dice en él (y un poco de contexto previo). Escribe el título y el caption de cada clip.

Título del video original: {title or '(sin título)'}
Contexto del creador: {context or '(ninguno)'}
Estilo deseado: {style or 'el que mejor encaje con el contenido'}

REGLAS
1. Basa todo SOLO en lo que se dice en el clip. No inventes nombres, cifras ni hechos.
2. El caption debe tener sentido por sí solo para alguien que no vio el video: di de qué trata, de forma concreta.
3. Caption en 2 líneas. Línea 1: gancho específico que use el detalle más fuerte, la frase más llamativa, la sorpresa o la pregunta clave del clip. Línea 2: una invitación natural a comentar, relacionada con el tema (una pregunta al público). NO uses frases genéricas como "dale like".
4. El gancho debe ser verdadero: el clip tiene que entregar lo que promete. Nada de clickbait falso.
5. Evita muletillas gastadas: "no te lo pierdas", "increíble", "no vas a creer", "tienes que ver".
6. Usa el mismo idioma y tono de quien habla (humor, serio, emotivo...). Máximo 2 emojis en total por caption.
7. "title": máximo 60 caracteres, concreto.
8. "hashtags": de 3 a 5, específicos del tema del clip (no solo #viral), sin espacios.

Responde SOLO un JSON: una lista con un objeto por clip, con las claves "id", "title", "caption" y "hashtags".

CLIPS:
{json.dumps(items, ensure_ascii=False)}"""
    data = _gemini_call(prompt, key)
    for d in data:
        try:
            i = int(d["id"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (0 <= i < len(clips)):
            continue
        cap = str(d.get("caption", "")).strip()
        if cap:
            clips[i]["caption"] = cap
        t = str(d.get("title", "")).strip()
        if t:
            clips[i]["title"] = t[:90]
        tags = [t if t.startswith("#") else "#" + t
                for t in (d.get("hashtags") or []) if isinstance(t, str)]
        if tags:
            clips[i]["hashtags"] = tags[:5]


# ------------------------------------------------------------------ subtitulos
def build_ass(words, start, end, fmt):
    if fmt == "vertical":
        W, H, fs, mv, outline = 1080, 1920, 78, 450, 5
    else:
        W, H, fs, mv, outline = 1920, 1080, 64, 70, 4
    head = (
        "[Script Info]\nScriptType: v4.00+\n"
        f"PlayResX: {W}\nPlayResY: {H}\nWrapStyle: 0\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
        "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
        "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,Arial,{fs},&H00FFFFFF,&H000000FF,&H00000000,&H80000000,-1,0,0,0,"
        f"100,100,0,0,1,{outline},2,2,80,80,{mv},1\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    ws = [w for w in words if w["e"] > start and w["s"] < end]
    chunks, cur = [], []
    for w in ws:
        if cur and (len(cur) >= 3 or w["s"] - cur[-1]["e"] > 0.6):
            chunks.append(cur)
            cur = []
        cur.append(w)
        if re.search(r"[.?!,;:]$", w["w"]):
            chunks.append(cur)
            cur = []
    if cur:
        chunks.append(cur)

    lines = []
    dur = end - start
    for i, ch in enumerate(chunks):
        s = max(ch[0]["s"] - start, 0)
        e = min(ch[-1]["e"] - start, dur)
        if i + 1 < len(chunks):
            nxt = chunks[i + 1][0]["s"] - start
            if 0 <= nxt - e < 0.35:
                e = nxt
        if e <= s:
            e = s + 0.2
        text = " ".join(x["w"] for x in ch).upper()
        text = text.replace("{", "(").replace("}", ")").replace("\n", " ")
        lines.append(f"Dialogue: 0,{ts(s)},{ts(e)},Default,,0,0,0,,{text}")
    return head + "\n".join(lines) + "\n"


# --------------------------------------------------------------------- render
def render_clip(src, clip, words, idx, outdir, fmt, subs, prefix="clip"):
    name = f"{prefix}_{idx:02d}"
    dur = clip["end"] - clip["start"]
    if subs:
        (outdir / f"{name}.ass").write_text(
            build_ass(words, clip["start"], clip["end"], fmt), encoding="utf-8")

    if fmt == "vertical":
        fc = ("[0:v]split[a][b];"
              "[a]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,gblur=sigma=30[bg];"
              "[b]scale=1080:1920:force_original_aspect_ratio=decrease[fg];"
              "[bg][fg]overlay=(W-w)/2:(H-h)/2,setsar=1")
    else:
        fc = ("[0:v]scale=1920:1080:force_original_aspect_ratio=decrease,"
              "pad=1920:1080:(ow-iw)/2:(oh-ih)/2,setsar=1")
    if subs:
        fc += f",ass={name}.ass"
    fc += "[v]"

    cmd = ["ffmpeg", "-y", "-ss", f"{clip['start']:.3f}", "-i", str(src.resolve()),
           "-t", f"{dur:.3f}", "-filter_complex", fc, "-map", "[v]", "-map", "0:a?",
           "-r", "30", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
           "-g", "60", "-keyint_min", "60", "-sc_threshold", "0",
           "-c:a", "aac", "-b:a", "160k", "-ac", "2", "-ar", "48000",
           "-movflags", "+faststart", f"{name}.mp4"]
    r = subprocess.run(cmd, cwd=outdir, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("ffmpeg falló: " + r.stderr[-400:])
    subprocess.run(["ffmpeg", "-y", "-ss", "1", "-i", f"{name}.mp4", "-frames:v", "1",
                    f"{name}.jpg"], cwd=outdir, capture_output=True)
    return name


# ------------------------------------------------------------------- Facebook
FB_VER = os.getenv("FB_GRAPH_VERSION", "v25.0")
GRAPH = f"https://graph.facebook.com/{FB_VER}"
RUPLOAD = f"https://rupload.facebook.com/video-upload/{FB_VER}"
PUB_LOG = []  # horas de las publicaciones hechas (limite de la API: 30 cada 24 h)
PUB_LOCK = threading.Lock()

FB_HINTS = {
    190: "El token venció o no es válido: genera uno nuevo.",
    102: "La sesión del token expiró: genera uno nuevo.",
    10: "Faltan permisos: el token necesita pages_manage_posts.",
    200: "Faltan permisos: el token necesita pages_manage_posts y ser de una Página que administras.",
    368: "Facebook bloqueó temporalmente la publicación.",
    4: "Límite de uso de Facebook: espera un rato.",
    17: "Límite de uso de Facebook: espera un rato.",
    32: "Límite de uso de Facebook: espera un rato.",
    613: "Límite de uso de Facebook: espera un rato.",
}


def _fb_req(method, url, step, **kw):
    try:
        return requests.request(method, url, **kw)
    except requests.exceptions.RequestException as e:
        raise RuntimeError(f"Facebook ({step}): no se pudo conectar ({type(e).__name__}). "
                           "Revisa tu internet, VPN o antivirus/firewall.") from None


def _fb_check(r, step):
    try:
        j = r.json()
    except ValueError:
        j = {}
    if r.status_code != 200 or "error" in j or j.get("success") is False:
        err = j.get("error") or j.get("debug_info") or {}
        msg = (err.get("message") if isinstance(err, dict) else None) or r.text[:200]
        hint = FB_HINTS.get(err.get("code")) if isinstance(err, dict) else None
        raise RuntimeError(f"Facebook ({step}): {msg}" + (f" → {hint}" if hint else ""))
    return j


def fb_check_connection(page_id, token):
    """Comprueba que el token sea de ESA Pagina y que Facebook responda."""
    r = _fb_req("GET", f"{GRAPH}/me", "conexión", params={"fields": "id,name"},
                headers={"Authorization": f"OAuth {token}"}, timeout=30)
    j = _fb_check(r, "conexión")
    if str(j.get("id")) != str(page_id):
        raise RuntimeError(
            f"Ese token pertenece a «{j.get('name')}» (id {j.get('id')}), no a la Página {page_id}. "
            "Necesitas el token de la PÁGINA (sale de /me/accounts), no el de tu usuario.")
    return j.get("name") or page_id


def fb_publish_reel(page_id, token, video_path, description, title=""):
    """Publica un Reel en una Pagina: iniciar sesion -> subir archivo -> publicar."""
    auth = {"Authorization": f"OAuth {token}"}
    r = _fb_req("POST", f"{GRAPH}/{page_id}/video_reels", "iniciar", headers=auth, timeout=60,
                json={"upload_phase": "start", "access_token": token})
    j = _fb_check(r, "iniciar")
    video_id = j["video_id"]
    upload_url = j.get("upload_url") or f"{RUPLOAD}/{video_id}"

    size = os.path.getsize(video_path)
    with open(video_path, "rb") as f:
        r = _fb_req("POST", upload_url, "subir video", timeout=900, data=f, headers={
            **auth, "offset": "0", "file_size": str(size),
            "Content-Type": "application/octet-stream"})
    _fb_check(r, "subir video")

    r = _fb_req("POST", f"{GRAPH}/{page_id}/video_reels", "publicar", headers=auth, timeout=60, data={
        "upload_phase": "finish", "video_id": video_id, "video_state": "PUBLISHED",
        "description": description[:2000], "title": title[:100], "access_token": token})
    _fb_check(r, "publicar")

    # Revisa unos segundos si Facebook rechaza el video al procesarlo
    for _ in range(12):
        time.sleep(5)
        try:
            r = requests.get(f"{GRAPH}/{video_id}", params={"fields": "status"},
                             headers=auth, timeout=30)
            st = r.json().get("status", {}) if r.status_code == 200 else {}
        except (requests.exceptions.RequestException, ValueError):
            continue
        for phase in ("uploading_phase", "processing_phase", "publishing_phase"):
            e = (st.get(phase) or {}).get("error")
            if e:
                raise RuntimeError("Facebook rechazó el video: " + str(e.get("message", e)))
        if st.get("video_status") in ("error", "upload_failed", "expired"):
            raise RuntimeError(f"Facebook no pudo procesar el video ({st.get('video_status')}).")
        if (st.get("publishing_phase") or {}).get("status") == "published" \
                or st.get("video_status") == "ready":
            break
    return video_id


def pub_blocked(max_day, spacing_min):
    """Devuelve el motivo si no toca publicar todavia (limite diario o espaciado)."""
    now = time.time()
    with PUB_LOCK:
        PUB_LOG[:] = [t for t in PUB_LOG if now - t < 86400]
        if len(PUB_LOG) >= min(max_day, 30):
            return "se alcanzó el máximo de publicaciones por día"
        if PUB_LOG and now - PUB_LOG[-1] < spacing_min * 60:
            return "aún no pasa el tiempo mínimo entre publicaciones"
    return None


def publish_result(r, outdir, page_id, token, text, fmt):
    """Publica un clip ya renderizado y anota el resultado dentro del propio clip."""
    try:
        if fmt != "vertical":
            raise RuntimeError("Facebook Reels necesita formato vertical 9:16.")
        if not (3 <= r["duration"] <= 90):
            raise RuntimeError("Facebook Reels acepta clips de 3 a 90 segundos.")
        vid = fb_publish_reel(page_id, token, outdir / r["file"], text, r["title"])
        r["fb_link"] = "https://www.facebook.com/reel/" + re.sub(r"\D", "", str(vid))
        r["fb_error"] = ""
        r["published"] = True
        with PUB_LOCK:
            PUB_LOG.append(time.time())
    except Exception as e:
        r["fb_error"] = str(e)[:300]
    return r["published"]


def auto_publish(results, outdir, p):
    """Publica solo los clips que la IA puntuo alto, respetando limites. El mejor va primero."""
    for r in results:
        score = r.get("score")
        if score is None:
            r["fb_error"] = "No se publicó solo: este clip no tiene puntaje de IA."
            continue
        if score < p["fb_min_score"]:
            r["fb_error"] = f"No se publicó solo: puntaje {score:g}, menor que {p['fb_min_score']:g}."
            continue
        why = pub_blocked(p["fb_max_day"], p["fb_spacing"])
        if why:
            r["fb_error"] = f"No se publicó solo: {why}."
            continue
        text = (r["caption"] + "\n\n" + r["hashtags"]).strip()
        publish_result(r, outdir, p["fb_page_id"], p["fb_token"], text, p["format"])


# ------------------------------------------- procesar un video (o un bloque de directo)
def process_video(job, job_id, src, title, p, outdir, prefix="clip"):
    set_progress(job, 30, "Preparando transcripción…")
    segs, _ = transcribe(src, p["model"], p["language"], job)
    if not segs:
        raise RuntimeError("No se detectó voz, no hay nada que subtitular.")

    set_progress(job, 66, "Buscando los mejores momentos…")
    clips = None
    job["method"] = "Automático (sin IA)"
    key = p.get("gemini_key") or os.getenv("GEMINI_API_KEY")
    if key:
        set_progress(job, 67, "La IA (Gemini) está eligiendo los mejores momentos…")
        try:
            clips = gemini_pick(segs, p["n"], p["min"], p["max"], title,
                                p["context"], p["style"], key)
            if clips:
                job["method"] = "IA (Gemini)"
        except Exception as e:  # si la IA falla, seguimos con el metodo automatico
            traceback.print_exc()
            job["warning"] = f"La IA no respondió ({e}). Se usó el método automático."
        if clips:
            set_progress(job, 68, "La IA está escribiendo los captions de cada clip…")
            try:
                refine_captions(clips, segs, title, p["context"], p["style"], key)
            except Exception as e:  # nos quedamos con los captions de la primera pasada
                traceback.print_exc()
                job["warning"] = f"No se pudieron mejorar los captions ({e}); se usaron los primeros."
    else:
        job["warning"] = ("Sin clave de Gemini: se usó el método automático básico. "
                          "Con la clave, la selección y los captions mejoran mucho.")
    if not clips:
        clips = heuristic_pick(segs, p["n"], p["min"], p["max"])
    if not clips:
        raise RuntimeError("No se encontraron fragmentos que cumplan la duración pedida.")

    all_words = [w for s in segs for w in s["words"]]
    results = []
    now = time.strftime("%H:%M")
    for k, c in enumerate(clips, 1):  # el mejor va primero
        set_progress(job, 70 + int(28 * (k - 1) / len(clips)),
                     f"Renderizando clip {k} de {len(clips)} en HD…")
        name = render_clip(src, c, all_words, k, outdir, p["format"], p["subs"], prefix)
        tags = " ".join(c["hashtags"])
        (outdir / f"{name}_caption.txt").write_text(
            f"{c['title']}\n\n{c['caption']}\n\n{tags}\n", encoding="utf-8")
        results.append({
            "title": c["title"], "caption": c["caption"], "hashtags": tags,
            "reason": c.get("reason", ""), "score": c.get("score"),
            "rank": k, "total": len(clips), "at": now,
            "file": f"{name}.mp4", "published": False, "fb_link": "", "fb_error": "",
            "start": round(c["start"], 1), "end": round(c["end"], 1),
            "duration": round(c["end"] - c["start"]),
            "video": f"/files/{job_id}/{name}.mp4",
            "thumb": f"/files/{job_id}/{name}.jpg",
        })
    if p.get("fb_auto"):
        auto_publish(results, outdir, p)
    return results


# ------------------------------------------------------------------ directos
def live_stream_inputs(url):
    opts = base_opts()
    opts["format"] = "b[height<=1080]/bv*[height<=1080]+ba/b"
    with yt_dlp.YoutubeDL(opts) as y:
        info = y.extract_info(url, download=False)
    return info, (info.get("requested_formats") or [info])


def build_record_cmd(fmts, outdir, start_number, chunk_s):
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error"]
    for f in fmts:
        hdr = f.get("http_headers") or {}
        if hdr:
            cmd += ["-headers", "".join(f"{k}: {v}\r\n" for k, v in hdr.items())]
        cmd += ["-i", f["url"]]
    if len(fmts) == 2:
        cmd += ["-map", "0:v:0", "-map", "1:a:0"]
    else:
        cmd += ["-map", "0:v:0", "-map", "0:a:0?"]
    cmd += ["-c", "copy", "-f", "segment", "-segment_time", str(chunk_s),
            "-segment_format", "mpegts", "-reset_timestamps", "1",
            "-segment_start_number", str(start_number), str(outdir / "chunk_%04d.ts")]
    return cmd


def nap(job, seconds):
    for _ in range(int(seconds)):
        if job["stop"]:
            return
        time.sleep(1)


def record_live(job_id, url, outdir, chunk_s, q):
    """Graba el directo en bloques; cada bloque terminado entra a la cola de proceso."""
    job = JOBS[job_id]
    enq, fails, next_num = set(), 0, 0

    def scan(final):
        files = sorted(outdir.glob("chunk_*.ts"))
        nums = [int(f.stem.split("_")[1]) for f in files]
        top = max(nums, default=-1)
        for f, nn in zip(files, nums):
            if nn in enq:
                continue
            if final or nn < top:  # un bloque esta completo cuando ya existe el siguiente
                enq.add(nn)
                if f.stat().st_size > 300_000:
                    q.put((nn, f))
                else:
                    f.unlink(missing_ok=True)
        job["queued"] = q.qsize()
        return top

    try:
        while not job["stop"] and fails < 5:
            try:
                info, fmts = live_stream_inputs(url)
            except Exception as e:
                fails += 1
                job["warning"] = f"No se pudo leer el directo ({str(e)[:120]}). Reintentando…"
                nap(job, 20)
                continue
            if not is_live(info):
                break  # el directo termino
            t0 = time.time()
            with open(outdir / "rec.log", "ab") as lg:
                proc = subprocess.Popen(build_record_cmd(fmts, outdir, next_num, chunk_s),
                                        stdout=subprocess.DEVNULL, stderr=lg)
                while proc.poll() is None:
                    if job["stop"]:
                        proc.terminate()
                        try:
                            proc.wait(timeout=20)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                        break
                    time.sleep(3)
                    scan(False)
            next_num = scan(True) + 1
            fails = fails + 1 if time.time() - t0 < 30 else 0
            if not job["stop"]:
                nap(job, 5 if fails == 0 else 15)
        if fails >= 5:
            try:
                tail = (outdir / "rec.log").read_bytes()[-300:].decode(errors="ignore")
            except OSError:
                tail = ""
            job["warning"] = "No se pudo grabar el directo. " + tail.strip()
    except Exception as e:
        traceback.print_exc()
        job["warning"] = f"Error al grabar: {e}"
    finally:
        q.put(None)


def run_live_job(job_id, p, info, outdir):
    job = JOBS[job_id]
    job["live"] = True
    q = queue.Queue()
    chunk_s = p["live_minutes"] * 60
    title = info.get("title", "")
    set_progress(job, 100, "Conectando al directo…")
    threading.Thread(target=record_live, args=(job_id, p["url"], outdir, chunk_s, q),
                     daemon=True).start()
    while True:
        job["queued"] = q.qsize()
        try:
            item = q.get(timeout=3)
        except queue.Empty:
            set_progress(job, 100, "Grabando el directo… el próximo bloque se procesa al completarse")
            continue
        if item is None:
            break
        nn, f = item
        try:
            res = process_video(job, job_id, f, title, p, outdir, prefix=f"b{nn:04d}")
            for r in res:
                r["block"] = nn + 1
            job["clips"] = job["clips"] + res  # asignacion atomica
            job["note"] = None
        except Exception as e:
            traceback.print_exc()
            job["note"] = f"Bloque {nn + 1}: {e}"
        finally:
            f.unlink(missing_ok=True)  # el bloque grabado pesa mucho: se borra al terminar
        job["chunks_done"] += 1
        job["queued"] = q.qsize()
    if job["chunks_done"] == 0 and not job["stop"]:
        job["status"] = "error"
        job["error"] = job["warning"] or "No se pudo grabar ningún bloque del directo."
    else:
        job["status"] = "done"
        job["message"] = f"Directo finalizado. Bloques procesados: {job['chunks_done']} · clips: {len(job['clips'])}"
        job["progress"] = 100


# ------------------------------------------------------------------- el trabajo
def run_job(job_id, p):
    job = JOBS[job_id]
    outdir = WORK / job_id
    outdir.mkdir(parents=True, exist_ok=True)
    try:
        if not shutil.which("ffmpeg"):
            raise RuntimeError("ffmpeg no está instalado o no está en el PATH.")
        set_progress(job, 1, "Leyendo el enlace…")
        info = probe(p["url"])
        if is_live(info):
            run_live_job(job_id, p, info, outdir)
            return
        if info.get("live_status") == "is_upcoming":
            raise RuntimeError("Ese directo todavía no empieza. Inténtalo cuando esté en vivo.")
        src = download_video(p["url"], outdir, job)
        job["clips"] = process_video(job, job_id, src, info.get("title", ""), p, outdir, "clip")
        job["status"] = "done"
        set_progress(job, 100, "¡Listo!")
    except Exception as e:
        traceback.print_exc()
        job["status"] = "error"
        job["error"] = str(e)


# ------------------------------------------------------------------------ rutas
@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.post("/api/jobs")
def create_job():
    d = request.get_json(force=True)
    url = (d.get("url") or "").strip()
    if not url.startswith(("http://", "https://")):
        return jsonify(error="Pega un link válido (http/https)."), 400
    try:
        min_s = max(15, int(d.get("min", 15)))
        max_s = min(180, int(d.get("max", 60)))
        n = max(1, min(15, int(d.get("n", 5))))
        live = max(5, min(60, int(d.get("live_minutes", 15))))
        fb_min_score = max(1.0, min(10.0, float(d.get("fb_min_score", 8))))
        fb_max_day = max(1, min(30, int(d.get("fb_max_day", 6))))
        fb_spacing = max(0, min(1440, int(d.get("fb_spacing", 60))))
    except (TypeError, ValueError):
        return jsonify(error="Valores numéricos inválidos."), 400
    fb_page = re.sub(r"\D", "", str(d.get("fb_page_id") or ""))
    fb_token = re.sub(r"[^A-Za-z0-9_\-.]", "", str(d.get("fb_token") or ""))
    fb_auto = bool(d.get("fb_auto"))
    gemini_key = re.sub(r"[^A-Za-z0-9_\-]", "", str(d.get("gemini_key") or ""))
    if fb_auto:
        if not (fb_page and fb_token):
            return jsonify(error="Para publicar solo necesitas el ID de la Página y el token de Facebook."), 400
        if not (gemini_key or os.getenv("GEMINI_API_KEY")):
            return jsonify(error="La publicación automática necesita la clave de Gemini (para saber cuáles clips son los mejores)."), 400
        if d.get("format") == "horizontal":
            return jsonify(error="Facebook Reels necesita formato vertical."), 400
        max_s = min(max_s, 90)  # limite de duracion de la API de Reels
    if min_s >= max_s:
        return jsonify(error="La duración mínima debe ser menor que la máxima."), 400
    params = {
        "url": url, "min": min_s, "max": max_s, "n": n, "live_minutes": live,
        "format": "horizontal" if d.get("format") == "horizontal" else "vertical",
        "subs": bool(d.get("subs", True)),
        "model": d.get("model") if d.get("model") in ("tiny", "base", "small", "medium") else "small",
        "language": d.get("language") or None,
        "context": str(d.get("context") or "")[:300],
        "style": str(d.get("style") or "")[:60],
        "gemini_key": gemini_key,
        "fb_auto": fb_auto, "fb_page_id": fb_page, "fb_token": fb_token,
        "fb_min_score": fb_min_score, "fb_max_day": fb_max_day, "fb_spacing": fb_spacing,
    }
    job_id = uuid.uuid4().hex[:12]
    JOBS[job_id] = new_job()
    JOBS[job_id]["format"] = params["format"]
    threading.Thread(target=run_job, args=(job_id, params), daemon=True).start()
    return jsonify(id=job_id)


@app.get("/api/jobs/<job_id>")
def job_status(job_id):
    job = JOBS.get(job_id)
    return (jsonify(job) if job else (jsonify(error="No existe"), 404))


@app.post("/api/jobs/<job_id>/stop")
def stop_job(job_id):
    job = JOBS.get(job_id)
    if not job:
        return jsonify(error="No existe"), 404
    job["stop"] = True
    return jsonify(ok=True)


def _fb_creds(d):
    return (re.sub(r"\D", "", str(d.get("page_id") or "")),
            re.sub(r"[^A-Za-z0-9_\-.]", "", str(d.get("token") or "")))


@app.post("/api/fb_test")
def fb_test():
    page_id, token = _fb_creds(request.get_json(force=True))
    if not (page_id and token):
        return jsonify(error="Escribe el ID de la Página y el token."), 400
    try:
        return jsonify(ok=True, name=fb_check_connection(page_id, token))
    except Exception as e:
        return jsonify(error=str(e)), 502


@app.post("/api/publish")
def publish_route():
    d = request.get_json(force=True)
    job_id = str(d.get("job_id", ""))
    job = JOBS.get(job_id) if re.fullmatch(r"[0-9a-f]{12}", job_id) else None
    if not job:
        return jsonify(error="Trabajo no encontrado."), 404
    clip = next((c for c in job["clips"] if c.get("file") == d.get("file")), None)
    if not clip:
        return jsonify(error="Clip no encontrado."), 404
    page_id, token = _fb_creds(d)
    if not (page_id and token):
        return jsonify(error="Falta el ID de la Página o el token de Facebook."), 400
    if clip["published"]:
        return jsonify(error="Este clip ya está publicado.", link=clip["fb_link"]), 400
    now = time.time()
    with PUB_LOCK:
        recent = [t for t in PUB_LOG if now - t < 86400]
    if len(recent) >= 30:
        return jsonify(error="Límite de Facebook: 30 Reels por API cada 24 horas."), 429
    text = str(d.get("text") or "").strip()[:2000] or (clip["caption"] + "\n\n" + clip["hashtags"])
    if publish_result(clip, WORK / job_id, page_id, token, text, job["format"]):
        return jsonify(ok=True, link=clip["fb_link"])
    return jsonify(error=clip["fb_error"]), 502


@app.get("/files/<job_id>/<path:name>")
def files(job_id, name):
    if not re.fullmatch(r"[0-9a-f]{12}", job_id):
        return "", 404
    return send_from_directory(WORK / job_id, name,
                               as_attachment=request.args.get("dl") == "1")


if __name__ == "__main__":
    print("Abre http://localhost:5000 en tu navegador")
    app.run(host="127.0.0.1", port=5000, debug=False)