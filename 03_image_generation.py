"""
Image Generation Tutorial
==========================
Generate images from text prompts using different providers.

Providers covered:
  1. OpenAI DALL-E 3 / GPT Image (gpt-image-1)
  2. Google Gemini Imagen
  3. Replicate (Flux, Stable Diffusion)

Run:
  python 03_image_generation.py
"""

import os
import base64
from pathlib import Path

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# 1. OpenAI Image Generation (DALL-E 3 & gpt-image-1)
# ---------------------------------------------------------------------------
def openai_image_gen():
    """
    OpenAI models:
      - dall-e-3     : great quality, prompt rewriting built in
      - gpt-image-1  : newest, best quality, supports editing

    Sizes: 1024x1024, 1024x1792, 1792x1024
    """
    from openai import OpenAI
    client = OpenAI()

    prompt = "A cozy coffee shop on a rainy day, watercolor style, warm lighting"

    # --- DALL-E 3 ---
    response = client.images.generate(
        model="dall-e-3",
        prompt=prompt,
        size="1024x1024",
        quality="hd",
        n=1,
    )
    image_url = response.data[0].url
    revised_prompt = response.data[0].revised_prompt
    print(f"[DALL-E 3] URL: {image_url}")
    print(f"[DALL-E 3] Revised prompt: {revised_prompt}")

    # Download and save
    import urllib.request
    output_path = OUTPUT_DIR / "dalle3_coffee_shop.png"
    urllib.request.urlretrieve(image_url, str(output_path))
    print(f"[DALL-E 3] Saved to {output_path}")

    # --- GPT Image 1 (returns base64 by default) ---
    response = client.images.generate(
        model="gpt-image-1",
        prompt="A futuristic city skyline at sunset, cyberpunk, neon lights",
        size="1024x1024",
        quality="high",
        n=1,
    )
    img_b64 = response.data[0].b64_json
    output_path = OUTPUT_DIR / "gpt_image_city.png"
    output_path.write_bytes(base64.b64decode(img_b64))
    print(f"[GPT Image] Saved to {output_path}")

    # --- Image Editing (inpainting with gpt-image-1) ---
    response = client.images.edit(
        model="gpt-image-1",
        image=open(str(output_path), "rb"),
        prompt="Add flying cars in the sky above the city",
    )
    img_b64 = response.data[0].b64_json
    edited_path = OUTPUT_DIR / "gpt_image_city_edited.png"
    edited_path.write_bytes(base64.b64decode(img_b64))
    print(f"[GPT Image Edit] Saved to {edited_path}")


# ---------------------------------------------------------------------------
# 2. Google Gemini Imagen
# ---------------------------------------------------------------------------
def google_imagen():
    """
    Google Imagen 3 via the Gemini API.
    High quality image generation with good text rendering.
    """
    import google.generativeai as genai

    genai.configure(api_key=os.environ.get("GOOGLE_API_KEY"))

    imagen = genai.ImageGenerationModel("imagen-3.0-generate-002")

    result = imagen.generate_images(
        prompt="A serene mountain lake at dawn with mist rising, photorealistic",
        number_of_images=1,
        aspect_ratio="16:9",
    )

    for i, image in enumerate(result.images):
        output_path = OUTPUT_DIR / f"google_imagen_{i}.png"
        image._pil_image.save(str(output_path))
        print(f"[Imagen] Saved to {output_path}")


# ---------------------------------------------------------------------------
# 3. Replicate — open source models (Flux, SD)
# ---------------------------------------------------------------------------
def replicate_image_gen():
    """
    Replicate hosts many open-source image models:
      - black-forest-labs/flux-1.1-pro  : best open model
      - stability-ai/sdxl               : Stable Diffusion XL
    """
    import replicate

    output = replicate.run(
        "black-forest-labs/flux-1.1-pro",
        input={
            "prompt": "An astronaut riding a horse on Mars, digital art, trending on artstation",
            "aspect_ratio": "1:1",
        },
    )

    # output is a FileOutput URL
    import urllib.request
    output_path = OUTPUT_DIR / "replicate_flux.png"
    urllib.request.urlretrieve(str(output), str(output_path))
    print(f"[Replicate Flux] Saved to {output_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("IMAGE GENERATION TUTORIAL")
    print("=" * 60)

    if os.environ.get("OPENAI_API_KEY"):
        print("\n--- OpenAI Image Generation ---")
        openai_image_gen()
    else:
        print("\n[SKIP] Set OPENAI_API_KEY to try DALL-E / GPT Image")

    if os.environ.get("GOOGLE_API_KEY"):
        print("\n--- Google Imagen ---")
        google_imagen()
    else:
        print("\n[SKIP] Set GOOGLE_API_KEY to try Imagen")

    if os.environ.get("REPLICATE_API_TOKEN"):
        print("\n--- Replicate (Flux) ---")
        replicate_image_gen()
    else:
        print("\n[SKIP] Set REPLICATE_API_TOKEN to try Replicate")

    print("\nDone! Check the 'outputs/' folder for images.")
