import sys
import os
import time

# Workaround for TestClient with lifespan in some environments
import asyncio

try:
    from fastapi.testclient import TestClient
    from main import app
except Exception as e:
    print(f"Import error: {e}")
    sys.exit(1)

print("Starting TestClient to trigger lifespan and load models...")
try:
    start = time.time()
    with TestClient(app) as client:
        print(f"Models loaded in {time.time() - start:.2f} seconds!")
        
        # Test frontend route
        response = client.get("/frontend/image-to-story")
        if response.status_code == 200:
            print("✅ Frontend /frontend/image-to-story is accessible.")
        else:
            print(f"❌ Frontend failed: {response.status_code}")
            sys.exit(1)
            
        # Test API route
        sample_img = "brad.jpg"
        if os.path.exists(sample_img):
            print(f"Testing API with {sample_img}...")
            start_api = time.time()
            with open(sample_img, "rb") as f:
                response = client.post(
                    "/api/image-to-story", 
                    files={"image": ("brad.jpg", f, "image/jpeg")}
                )
            if response.status_code == 200:
                data = response.json()
                print(f"✅ API Success in {time.time() - start_api:.2f} seconds!")
                print(f"Caption:   {data.get('caption')}")
                print(f"Mood:      {data.get('mood')}")
                print(f"Storyline: {data.get('storyline')}")
            else:
                print(f"❌ API Failed: {response.status_code} - {response.text}")
                sys.exit(1)
        else:
            print(f"⚠️ Sample image {sample_img} not found, skipping API call test.")
except Exception as e:
    print(f"❌ Error during test: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("✅ All tests passed.")
