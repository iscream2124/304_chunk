from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from flair.data import Sentence
from flair.models import SequenceTagger

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

tagger = SequenceTagger.load("flair/chunk-english")

COLORS = {
    "NP": "#4f9cf9",
    "VP": "#f97316",
    "PP": "#22c55e",
    "ADVP": "#a855f7",
    "ADJP": "#ec4899",
    "SBAR": "#eab308",
    "PRT": "#14b8a6",
    "CONJP": "#f43f5e",
    "INTJ": "#6366f1",
    "LST": "#84cc16",
    "UCP": "#fb923c",
}


class TextInput(BaseModel):
    text: str


@app.get("/", response_class=HTMLResponse)
def index():
    return open("index.html").read()


@app.post("/chunk")
def chunk(body: TextInput):
    sentence = Sentence(body.text)
    tagger.predict(sentence)
    spans = [
        {
            "text": span.text,
            "label": span.tag,
            "start": span.start_position,
            "end": span.end_position,
            "color": COLORS.get(span.tag, "#94a3b8"),
        }
        for span in sentence.get_spans()
    ]
    return {"spans": spans, "tokens": [t.text for t in sentence.tokens]}
