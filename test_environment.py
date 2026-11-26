
import pandas as pd
import numpy as np
import sklearn
import matplotlib
import plotly
import streamlit
import ollama
import pydantic
import datasets
import importlib.metadata

print("========== ENVIRONMENT TEST ==========")

print("Python environment: OK")
print("Pandas:", pd.__version__)
print("NumPy:", np.__version__)
print("Scikit-learn:", sklearn.__version__)
print("Matplotlib:", matplotlib.__version__)
print("Plotly:", plotly.__version__)
print("Streamlit:", streamlit.__version__)
print("Ollama:", importlib.metadata.version("ollama"))
print("Pydantic:", pydantic.__version__)
print("Datasets:", datasets.__version__)

print("\nAll libraries imported successfully!")
print("======================================")
