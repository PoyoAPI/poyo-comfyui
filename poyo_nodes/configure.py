from __future__ import annotations

from getpass import getpass

from .config import DEFAULT_BASE_URL, save_config


def main() -> None:
    api_key = getpass("PoYo API key: ").strip()
    if not api_key:
        raise SystemExit("API key is required")
    base_url = input(f"PoYo base URL [{DEFAULT_BASE_URL}]: ").strip() or DEFAULT_BASE_URL
    path = save_config(api_key, base_url)
    print(f"PoYo configuration saved to {path}. The API key was not printed.")


if __name__ == "__main__":
    main()
