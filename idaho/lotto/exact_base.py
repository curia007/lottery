"""Print the local path of the base checkpoint required by this adapter."""
from huggingface_hub import snapshot_download

BASE = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"
REVISION = "a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3"

if __name__ == "__main__":
    print(snapshot_download(repo_id=BASE, revision=REVISION,
                            allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.md"]))
