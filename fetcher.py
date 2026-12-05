
import kagglehub
import os

NOTEBOOK_ID = "yossefmoftah/model-explainability-in-industrial-image-detection"

os.makedirs("artifacts", exist_ok=True)

path = kagglehub.notebook_output_download(
    NOTEBOOK_ID,
    output_dir="artifacts",
    force_download=True
)

print("\nDownload completed!")
print("Output directory:", path)

for root, dirs, files in os.walk(path):
    for file in files:
        print(os.path.join(root, file))
