"""Serve M4 doorway scores from the team's PaliGemma or Ollama vision model."""
import argparse
import base64
import io
import json
import math
from urllib.request import Request, urlopen
from wsgiref.simple_server import make_server

from PIL import Image


def ollama_scores(model, jpeg):
    """팀 GPU의 시각 모델에서 세 방 후보의 첫 답변 토큰 로그 확률을 얻는다."""
    rooms = {"A": "classroom", "B": "medical", "C": "cafeteria"}
    prompt = ("Identify the room visible through the doorway in this simulated building. "
              "A means a classroom (student desks or a teaching board), B means an infirmary "
              "(hospital beds or medical equipment), C means a cafeteria (dining tables or food service). "
              "Answer only A, B, or C.")
    body = {"model": model, "messages": [{"role": "user", "content": prompt,
                                          "images": [base64.b64encode(jpeg).decode("ascii")]}],
            "think": False, "stream": False, "logprobs": True, "top_logprobs": 20,
            "options": {"temperature": 0, "num_predict": 4, "num_ctx": 4096}}
    req = Request("http://127.0.0.1:11434/api/chat", json.dumps(body).encode(),
                  {"Content-Type": "application/json"})
    with urlopen(req, timeout=120) as response:
        result = json.load(response)
    for token in result["logprobs"]:
        if token["token"].strip().upper() not in rooms:
            continue
        top = token["top_logprobs"]
        lowest = min(option["logprob"] for option in top)
        scores = {}
        for letter, room in rooms.items():
            probs = [math.exp(o["logprob"]) for o in top if o["token"].strip().upper() == letter]
            # An omitted token has probability at most that of the last returned candidate.
            scores[room] = math.log(sum(probs)) if probs else lowest
        return scores
    raise ValueError("Vision model did not return a room choice")


def main():
    """Load the checkpoint once and serve candidate answer scores."""
    parser = argparse.ArgumentParser(description=__doc__)
    backend = parser.add_mutually_exclusive_group(required=True)
    backend.add_argument("checkpoint", nargs="?", help="Local PaliGemma mix checkpoint directory")
    backend.add_argument("--ollama", metavar="MODEL", help="Team Ollama vision model on localhost")
    parser.add_argument("--projector", help="Apply the team's projector.safetensors to the base checkpoint")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8044)
    args = parser.parse_args()

    if args.ollama and args.projector:
        parser.error("--projector requires a PaliGemma checkpoint")
    if args.checkpoint:
        from model import load_scorer
        score = load_scorer(args.checkpoint, projector=args.projector)

    def score_request(env, start_response):
        """Return mean answer-token log likelihoods for the submitted view."""
        if env["REQUEST_METHOD"] == "GET" and env["PATH_INFO"] == "/health":
            start_response("200 OK", [("Content-Type", "application/json")])
            return [json.dumps({"model": args.ollama or "PaliGemma", "projector": bool(args.projector)}).encode()]
        if env["REQUEST_METHOD"] != "POST" or env["PATH_INFO"] != "/scores":
            start_response("404 Not Found", [])
            return [b"POST a JPEG to /scores"]
        size = int(env.get("CONTENT_LENGTH") or 0)
        if not 0 < size <= 4_000_000:
            start_response("400 Bad Request", [])
            return [b"Invalid image size"]
        jpeg = env["wsgi.input"].read(size)
        if args.ollama:
            scores = ollama_scores(args.ollama, jpeg)
        else:
            with Image.open(io.BytesIO(jpeg)) as source:
                scores = score(source.convert("RGB"))
        start_response("200 OK", [("Content-Type", "application/json")])
        return [json.dumps(scores, allow_nan=False).encode()]

    with make_server(args.host, args.port, score_request) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
