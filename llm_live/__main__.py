"""Cross-platform launcher: python -m llm_live [--port 8618]"""

import argparse

import uvicorn

from .server import app


def main():
    parser = argparse.ArgumentParser(description="Guest Chat Live server")
    parser.add_argument("--port", type=int, default=8618)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
