# cartoons_identifier

A small Flask web application that uses Pillow and Gemini (`gemini-3.5-flash-lite`) via `google-genai` to identify cartoons from uploaded JPG, PNG, or WEBP images (up to 12 MB).

## Features

- Upload JPG, PNG, or WEBP images (max 12 MB) with instant preview.
- Validates images, fixes EXIF orientation, resizes to a maximum of 1024 px, and strips hidden metadata (including GPS) in memory as a clean JPEG.
- Never stores uploaded images permanently.
- Returns structured JSON results displayed in colourful, mobile-friendly cards.
- Keeps `GEMINI_API_KEY` server-side in `.env` (excluded from Git via `.gitignore`).

## Setup and Running (Windows PowerShell)

1. Create a virtual environment:
   ```powershell
   python -m venv .venv
   ```
2. Activate the virtual environment:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
3. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
4. Create a `.env` file containing your API key:
   ```env
   GEMINI_API_KEY=your_api_key_here
   ```
5. Run the app:
   ```powershell
   python app.py
   ```
6. Open `http://127.0.0.1:5000` in your browser.
"# cartoons_identifier" 
