from collections import Counter

from fastapi import FastAPI, HTTPException, Query, UploadFile

import detector

app = FastAPI(title="Architectural Drawing Analysis API")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyze")
async def analyze(file: UploadFile, confidence: float = Query(0.4, ge=0.05, le=0.95)):
    data = await file.read(10_000_001)
    if len(data) > 10_000_000:
        raise HTTPException(413, "File is larger than 10 MB")
    try:
        _, found = detector.detect(data, confidence)
    except ValueError as error:
        raise HTTPException(400, str(error))
    except FileNotFoundError as error:
        raise HTTPException(503, str(error))
    return {"file": file.filename, "counts": Counter(d["element"] for d in found), "detections": found}
