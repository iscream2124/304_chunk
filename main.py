from flair.data import Sentence
from flair.models import SequenceTagger

tagger = SequenceTagger.load("flair/chunk-english")


def chunk(text: str) -> list[dict]:
    sentence = Sentence(text)
    tagger.predict(sentence)

    results = []
    for span in sentence.get_spans("np"):
        results.append({"text": span.text, "label": span.tag, "start": span.start_position, "end": span.end_position})
    return results


if __name__ == "__main__":
    examples = [
        "The quick brown fox jumps over the lazy dog.",
        "Apple released a new iPhone last week.",
        "She loves reading books about machine learning.",
    ]

    for text in examples:
        print(f"\nInput: {text}")
        sentence = Sentence(text)
        tagger.predict(sentence)
        for span in sentence.get_spans():
            print(f"  [{span.tag}] '{span.text}' (pos {span.start_position}-{span.end_position})")
