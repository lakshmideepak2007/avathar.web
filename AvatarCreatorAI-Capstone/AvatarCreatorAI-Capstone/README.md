# Avatar Creator AI — Capstone Project

A Streamlit web app for photo stylization and custom vector cartoon avatars. The built-in features work without an API key.

## Features
- Upload JPG, JPEG, or PNG images
- Cartoon, soft portrait, pixel art, and classic photo styles
- Adjustable contrast and color intensity
- Optional circular profile avatar
- Download photo avatars as PNG
- Customize a vector cartoon avatar's hair, eyes, skin, clothing, and background
- Download cartoon avatars as SVG

## Run on Windows / VS Code
1. Extract the ZIP and open the folder in VS Code.
2. Open Terminal → New Terminal.
3. Run:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   python -m streamlit run streamlit_app.py
   ```
4. Open the local URL printed in the terminal, usually `http://localhost:8501`.

If PowerShell blocks activation, you can skip activation and run:
```powershell
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

## Deploy on Streamlit Community Cloud
1. Upload these project files to a GitHub repository.
2. Visit https://share.streamlit.io/ and connect GitHub.
3. Create an app using your repository and branch.
4. Set Main file path to `streamlit_app.py`, then deploy.
5. No Secrets or API token are required for the included features.

## Project abstract
Avatar Creator AI is a web-based customization tool built with Python, Streamlit, and Pillow. It offers photo stylization options and a vector cartoon avatar builder. Users can upload an image, select a style, customize the output, preview it, and download the result. The project demonstrates interactive web development, image processing, and downloadable media generation.

## Important limitation
Photo styles use local image-processing effects; they do not perform semantic generative-AI transformation. A genuine model-backed transformation would require a local generative model or external model service and may have hardware, licensing, or token requirements.
