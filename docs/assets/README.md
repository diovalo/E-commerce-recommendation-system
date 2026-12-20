# Regenerate the ShopSense demonstration

Run from the repository root on Windows with Chrome, Segoe UI and the configured ShopSense environment. The catalogue, trained artifacts, multilingual encoder and a working Groq configuration are required. Live chat consumes inference quota and sends the sample conversation and matching catalogue data to Groq. Chrome loads public product images. No media is uploaded.

```powershell
.venv\Scripts\python -m pip install playwright pillow imageio-ffmpeg
.venv\Scripts\python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8517 --server.headless true --browser.gatherUsageStats false
```

In another terminal run the following command.

```powershell
.venv\Scripts\python -B docs/assets/regenerate_demo.py
```

Playwright records actual UI states and typing in a fresh 1920×1080 session. The script hides development controls, waits for visible images and charts, and saves PNGs in screenshots/. It cuts loading time, adds captions and encodes a silent H.264 video and shorter GIF in demo/. FFmpeg decodes both exports as a final check.

Use `--capture-only` for screenshots or `--render-only` to encode the latest complete local capture again. Intermediate frames stay in the ignored .local/demo-capture directory. After a successful chat capture, `--reuse-chat` keeps those chat frames and product identifiers while refreshing the other views. Use a fresh run when the catalogue or assistant changes. Live selections can vary. Inspect the results before publishing, especially if a run stopped before all files were refreshed.
