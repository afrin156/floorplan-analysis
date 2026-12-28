# AI-Powered Architectural Drawing & Image Analysis System

Detects doors, windows, stairs, toilets and tables in floor-plan images.

**Tech:** Python, OpenCV, YOLO, PyTorch, FastAPI, Streamlit

## Run
```bash
sudo apt install libgl1 libglib2.0-0
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python generate_data.py
python train.py          # slow on CPU
python evaluate.py
streamlit run app.py     # upload samples/plan.png
uvicorn api:app          # API docs at http://localhost:8000/docs
pytest
```

## Limitations
The model is trained only on simple synthetic drawings. Real architectural drawings use different
symbols, so results on them will be poor without training on labelled real plans.
