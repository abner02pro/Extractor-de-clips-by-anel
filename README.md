# Clipper – generador de clips para Facebook

## 1. Instalar (una sola vez)
1. Python 3.10+  → https://www.python.org/downloads/ (marca "Add to PATH")
2. ffmpeg:
   - Windows: `winget install Gyan.FFmpeg`  (cierra y abre la terminal)
   - Mac: `brew install ffmpeg`
   - Linux: `sudo apt install ffmpeg`
3. En la carpeta del proyecto:
   ```
   python -m venv venv
   venv\Scripts\activate        (Mac/Linux: source venv/bin/activate)
   pip install -r requirements.txt
   ```

## 2. Usar
```
python app.py
```
Abre http://localhost:5000, pega el link y pulsa "Generar clips".
Los archivos quedan en la carpeta `workspace/<id>/` (video .mp4, miniatura .jpg y caption .txt).

## 3. Opcional: IA gratis para elegir mejor los momentos y escribir captions
Crea una clave en https://aistudio.google.com/apikey y antes de `python app.py`:
- Windows (PowerShell): `$env:GEMINI_API_KEY="tu_clave"`
- Mac/Linux: `export GEMINI_API_KEY="tu_clave"`

## 4. Si un sitio pide login (TikTok, Facebook, YouTube con restricción)
Exporta tus cookies con la extensión "Get cookies.txt LOCALLY" y guarda el archivo como `cookies.txt` junto a `app.py`.

## 5. Actualizar yt-dlp (si un sitio deja de funcionar)
`pip install -U yt-dlp`
