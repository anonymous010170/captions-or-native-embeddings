

import os
from io import BytesIO
from PIL import Image
from google import genai
from google.genai import types

def edit_image(image_path:str,output_path:str,prompt:str):
    client = genai.Client(api_key=os.environ.get("GOOGLE_API_KEY"))
    input_image = Image.open(image_path)
    print("Sending request to Gemini...")
    
    response = client.models.generate_content(
        model="gemini-3.1-flash-image",
        #model="gemini-2.5-flash-image",
        
        contents=[input_image, prompt],
        config=types.GenerateContentConfig(
            # answer with modified image
            response_modalities=["IMAGE"] 
        )
    )
    image_saved = False
    for part in response.candidates[0].content.parts:
        if part.inline_data is not None:
            # Convert bytes back into a viewable PIL Image
            edited_image = Image.open(BytesIO(part.inline_data.data))
            edited_image.save(output_path)
            print("Success! Edited image saved as 'edited_output_image.png'")
            image_saved = True
        elif part.text is not None:
            print(f"Model message: {part.text}")
    if not image_saved:
        print("No image was returned. Check the model output message.")