# Sample Images for Offline OCR Testing

Generate synthetic bus departure board and book label PNG images locally (requires `Pillow`):

```bash
python data/samples/generate_samples.py
```

Then test the OCR and transit parsing pipeline on the generated PNGs:

```bash
ai-companion --image data/samples/bus_departure_sample.png bus
ai-companion --image data/samples/book_page_sample.png ocr
```
