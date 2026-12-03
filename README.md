# AI Text Generation with Streamlit (Arabic & English)

An interactive AI text generation web application supporting both **Arabic** and **English**, built with **Streamlit**, **PyTorch**, and **Hugging Face Transformers**.

## Key Features

- **Multi-Language & Multi-Model Support**: Generate text in English using **GPT-2** and **DistilGPT-2**, and in Arabic using **AraGPT2**.
- **Customizable Generation Controls**: Fine-tune text generation parameters directly from the interface.
- **CPU-Optimized Execution**: Engineered for smooth execution on CPU environments without requiring a dedicated GPU.
- **Automatic Model Caching (`.pkl`)**: Automatically initializes and saves models in `.pkl` format on the first run for faster subsequent loading.

## Tech Stack

- **Python**
- **Streamlit**
- **PyTorch**
- **Hugging Face Transformers**

## Getting Started

1. **Install the required dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the application:**
   ```bash
   streamlit run app.py
   ```
