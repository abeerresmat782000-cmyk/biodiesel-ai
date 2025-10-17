
# AI-based Biodiesel Property Predictor

This is a simple Streamlit application developed as a graduation project demonstration for Chemical Engineering students.
The app trains small linear regression models on synthetic data to predict biodiesel yield, density, and viscosity based on experimental parameters (methanol ratio, catalyst concentration, reaction temperature, reaction time, and catalyst type).

## Files
- biodiesel_app.py : Streamlit application (main file)
- requirements.txt : Python dependencies
- README.md : This file

## How to run locally
1. Create a Python environment (recommended):
   - python -m venv venv
   - source venv/bin/activate   (Linux / macOS) or venv\Scripts\activate (Windows)

2. Install requirements:
   - pip install -r requirements.txt

3. Run the app:
   - streamlit run biodiesel_app.py

## Deploy to Streamlit Cloud (share.streamlit.io)
1. Push this project to a GitHub repository.
2. Sign in to https://share.streamlit.io with your GitHub account.
3. Click "New app" and connect to the repository and file `biodiesel_app.py`.
4. Deploy — Streamlit Cloud will install requirements from `requirements.txt` and run the app online.

---
Note: The AI models here are trained on synthetic data to simulate trends; replace with experimental dataset collected by students to get real predictive performance.
