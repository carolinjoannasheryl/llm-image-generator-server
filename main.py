import os
from io import BytesIO
from PIL import Image
from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, Form
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from google import genai

# Load env variables
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("❌ GEMINI_API_KEY not set in environment!")

# Initialize Gemini client
client = genai.Client(api_key=api_key)

# FastAPI app
app = FastAPI()

# ✅ Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:4200"],  # Angular dev server
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Directory to save generated images
OUTPUT_DIR = "generated_images"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ✅ Serve static files
app.mount("/static", StaticFiles(directory=OUTPUT_DIR), name="static")

# Image generation function
def generate_image(prompt: str, image_bytes: bytes, output_prefix: str):
    response = client.models.generate_content(
        model="gemini-2.5-flash-image-preview",
        contents=[
            {"role": "user", "parts": [
                {"text": prompt},
                {"inline_data": {
                    "mime_type": "image/png",
                    "data": image_bytes
                }}
            ]}
        ],
        config={
            "response_modalities": ["TEXT", "IMAGE"]
        }
    )

    results = []
    for i, part in enumerate(response.candidates[0].content.parts):
        if part.text:
            results.append({"type": "text", "content": part.text})
        elif part.inline_data:
            img = Image.open(BytesIO(part.inline_data.data))
            filename = f"{output_prefix}_{i}.png"
            save_path = os.path.join(OUTPUT_DIR, filename)
            img.save(save_path)
            # ✅ Return public URL instead of local path
            results.append({
                "type": "image",
                "url": f"http://localhost:8000/static/{filename}"
            })
    return results


# API Endpoint
@app.post("/generate-image/")
async def generate_image_api(
    prompt: str = Form(...),
    file: UploadFile = None
):
    if not file:
        return JSONResponse({"error": "No image uploaded"}, status_code=400)

    image_bytes = await file.read()
    output_prefix = "generated_output"

    try:
        results = generate_image(prompt, image_bytes, output_prefix)
        return {"results": results}
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)
