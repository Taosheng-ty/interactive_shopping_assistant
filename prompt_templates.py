"""Prompt templates for virtual try-on & product visualization.

GPT Image 1 / DALL-E 3 (image) and Seedance 2.0 (video) templates.
Placeholders: {subject_description}, {product_name}, {product_description}, {style_notes}
Usage: fill_template("clothing", subject_description="young woman ...", ...)
"""

# -- Image Templates (GPT Image 1 / DALL-E 3) --------------------------------
IMAGE_TEMPLATES = {
    "clothing": (
        "Photorealistic image of {subject_description} wearing {product_name}: "
        "{product_description}. Clothing fits naturally with realistic draping and "
        "wrinkles. Full body, neutral pose. {style_notes}. Studio lighting, 4K."
    ),
    "clothing_casual": (
        "Lifestyle photo of {subject_description} casually wearing {product_name}: "
        "{product_description}. Relaxed candid pose, cafe or park background. "
        "{style_notes}. Soft natural lighting."
    ),
    "watch": (
        "Close-up of {subject_description}'s wrist wearing {product_name}: "
        "{product_description}. Wrist angled to showcase the face. Sharp focus, "
        "shallow depth of field. {style_notes}. Product photography lighting."
    ),
    "sunglasses": (
        "Portrait of {subject_description} wearing {product_name}: "
        "{product_description}. Glasses sit naturally, slight lens reflection. "
        "Head and shoulders. {style_notes}. Golden hour, fashion editorial."
    ),
    "necklace": (
        "Upper body portrait of {subject_description} wearing {product_name}: "
        "{product_description}. Necklace drapes naturally on the neckline. "
        "Realistic texture and reflections. {style_notes}. Jewelry catalog quality."
    ),
    "bag": (
        "Full body photo of {subject_description} carrying {product_name}: "
        "{product_description}. Bag held naturally at side or over shoulder. "
        "Accurate proportions. {style_notes}. Fashion lookbook style."
    ),
    "pet_collar": (
        "Photo of {subject_description} wearing {product_name}: "
        "{product_description}. Collar fits comfortably, pet looks happy and "
        "relaxed facing camera. {style_notes}. Bright natural light, bokeh."
    ),
    "pet_bandana": (
        "Portrait of {subject_description} wearing {product_name}: "
        "{product_description}. Bandana tied neatly, pet sitting upright. "
        "{style_notes}. Warm tones, pet photography style."
    ),
    "pet_outfit": (
        "Full body of {subject_description} wearing {product_name}: "
        "{product_description}. Outfit fits naturally without restricting movement. "
        "Pet on all fours. {style_notes}. Indoor home, warm lighting."
    ),
    "furniture": (
        "Interior design photo of {product_name}: {product_description}, placed in "
        "{subject_description}. Integrates naturally with existing style and scale. "
        "{style_notes}. Architectural photography, natural window light."
    ),
    "wall_decor": (
        "Room photo of {product_name}: {product_description}, mounted on wall in "
        "{subject_description}. Eye level, properly scaled to wall and furniture. "
        "{style_notes}. Bright airy interior, lifestyle magazine style."
    ),
    "electronics_in_use": (
        "Lifestyle photo of {subject_description} using {product_name}: "
        "{product_description}. Natural interaction, realistic proportions. "
        "{style_notes}. Modern clean environment, tech editorial lighting."
    ),
    "electronics_on_desk": (
        "Top-down flat lay of {product_name}: {product_description}, on "
        "{subject_description}. Clean organized composition with accessories. "
        "{style_notes}. Even soft lighting, product photography, 4K."
    ),
    "makeup_applied": (
        "Beauty portrait of {subject_description} wearing {product_name}: "
        "{product_description}. Applied naturally, enhancing features. Realistic "
        "skin texture. {style_notes}. Ring light, beauty editorial."
    ),
    "skincare_result": (
        "Before/after split portrait of {subject_description} showing results of "
        "{product_name}: {product_description}. Healthy glowing skin on 'after' "
        "side. Same lighting both halves. {style_notes}. Clinical yet flattering."
    ),
}

# -- Video Templates (Seedance 2.0) ------------------------------------------
VIDEO_TEMPLATES = {
    "product_rotation": (
        "5-second smooth 360-degree turnaround of {product_name}: "
        "{product_description}. Rotates on white pedestal, fixed camera, even "
        "studio lighting. {style_notes}. Seamless loop, commercial quality."
    ),
    "product_reveal": (
        "5-second cinematic unboxing of {product_name}: {product_description}. "
        "Lid lifts, camera pushes in, soft glow reveal. Slow motion. "
        "{style_notes}. Dark background, dramatic spotlight, luxury feel."
    ),
    "tryon_walk": (
        "5-second video of {subject_description} walking toward camera wearing "
        "{product_name}: {product_description}. Confident stride, realistic fabric "
        "motion. {style_notes}. Runway lighting, slow motion, shallow DOF."
    ),
    "tryon_pose": (
        "5-second video of {subject_description} doing a spin and pose wearing "
        "{product_name}: {product_description}. Shows front, side, back views. "
        "{style_notes}. Urban backdrop, golden hour, handheld camera feel."
    ),
    "pet_playing": (
        "5-second video of {subject_description} playing while wearing "
        "{product_name}: {product_description}. Running, jumping, wagging tail. "
        "Product stays secure. {style_notes}. Sunny backyard, slow-motion moments."
    ),
    "pet_walking": (
        "5-second video of {subject_description} walking on leash with "
        "{product_name}: {product_description}. Steady trot, product visible. "
        "{style_notes}. Park path, dappled sunlight, tracking camera."
    ),
    "room_walkthrough": (
        "5-second camera dolly through {subject_description} featuring "
        "{product_name}: {product_description}. Glides from doorway toward product. "
        "{style_notes}. Interior showcase, natural window light."
    ),
}


def fill_template(category: str, template_type: str = "image", **kwargs) -> str:
    """Look up a template by category and fill all placeholders.

    Args:
        category: Key in IMAGE_TEMPLATES or VIDEO_TEMPLATES.
        template_type: "image" or "video".
        **kwargs: subject_description, product_name, product_description, style_notes.
    """
    defaults = {"subject_description": "", "product_name": "",
                "product_description": "", "style_notes": "photorealistic, high resolution"}
    defaults.update(kwargs)
    templates = IMAGE_TEMPLATES if template_type == "image" else VIDEO_TEMPLATES
    if category not in templates:
        raise KeyError(f"Unknown {template_type} category '{category}'. "
                       f"Available: {list(templates.keys())}")
    return templates[category].format(**defaults)
