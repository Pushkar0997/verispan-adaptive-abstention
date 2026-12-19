"""Upload VeriSpan-Qwen3-4B LoRA weights and verified MODEL_CARD.md to Hugging Face."""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path
from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent
LORA_DIR = ROOT / "artifacts" / "verispan_qwen3_4b_lora"
MODEL_CARD = ROOT / "MODEL_CARD.md"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", default="PushkarKumar/verispan-qwen3-4b-abstention")
    parser.add_argument("--public", action="store_true", help="Create/flip repo public (default: private)")
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN") or (Path.home() / ".cache" / "huggingface" / "token").read_text(encoding="utf-8").strip()
    api = HfApi(token=token)
    who = api.whoami()
    print("Authenticated on HF as:", who.get("name"))

    # Copy our verified MODEL_CARD.md into the LoRA directory as README.md
    shutil.copy2(MODEL_CARD, LORA_DIR / "README.md")

    api.create_repo(repo_id=args.repo_id, repo_type="model", private=not args.public, exist_ok=True)
    api.upload_folder(
        folder_path=str(LORA_DIR),
        repo_id=args.repo_id,
        repo_type="model",
        commit_message="Upload VeriSpan-Qwen3-4B LoRA adapter and verified model card",
    )
    if args.public:
        api.update_repo_visibility(repo_id=args.repo_id, repo_type="model", private=False)
    print(f"Uploaded cleanly to https://huggingface.co/{args.repo_id} (private={not args.public})")


if __name__ == "__main__":
    main()
