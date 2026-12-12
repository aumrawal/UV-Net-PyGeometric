"""
Create (or update) the Hugging Face Space for the STEP upload demo and upload the code and checkpoint.

Run from the repository root on a machine where you are logged in to Hugging Face
(`pip install huggingface_hub`, then `hf auth login` or `huggingface-cli login`):

    python demo/space/push_space.py --space <your-hf-username>/uvnet-feature-demo \
        --checkpoint results/mfcadpp_full/<run>/best.pt

The Space is created private unless you pass --public. Your token stays in your local login;
this script never reads or prints it.
"""
import argparse
import pathlib

from huggingface_hub import HfApi

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = pathlib.Path(__file__).resolve().parent

CODE = [
    "uvnet_pyg/*.py",
    "datasets/*.py",
    "process/step_to_pyg.py",
    "demo/*.py",
    "demo/requirements.txt",
    "demo/samples/*.step",
    "demo/samples/*.stp",
    "demo/space/environment.yml",
    "LICENSE",
]


def main():
    p = argparse.ArgumentParser("Push the UV-Net demo to a Hugging Face Space")
    p.add_argument("--space", required=True, help="<username>/<space-name>")
    p.add_argument("--checkpoint", required=True, help="Trained MFCAD++ best.pt")
    p.add_argument("--public", action="store_true", help="Create the Space public (default: private)")
    args = p.parse_args()

    ckpt = pathlib.Path(args.checkpoint)
    if not ckpt.is_file():
        raise SystemExit(f"No checkpoint at {ckpt}")

    api = HfApi()
    url = api.create_repo(args.space, repo_type="space", space_sdk="docker",
                          private=not args.public, exist_ok=True)
    print(f"Space: {url}")
    api.upload_folder(repo_id=args.space, repo_type="space", folder_path=str(ROOT),
                      allow_patterns=CODE, commit_message="Upload demo code")
    api.upload_file(repo_id=args.space, repo_type="space", path_or_fileobj=str(HERE / "Dockerfile"),
                    path_in_repo="Dockerfile", commit_message="Dockerfile")
    api.upload_file(repo_id=args.space, repo_type="space", path_or_fileobj=str(HERE / "README.md"),
                    path_in_repo="README.md", commit_message="Space card")
    api.upload_file(repo_id=args.space, repo_type="space", path_or_fileobj=str(ckpt),
                    path_in_repo="checkpoint/best.pt", commit_message="MFCAD++ checkpoint")
    print("Uploaded. The Space now builds; follow the Logs tab on its page.")


if __name__ == "__main__":
    main()
