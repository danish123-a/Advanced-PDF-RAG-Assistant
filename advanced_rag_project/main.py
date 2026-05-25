import gradio as gr
import threading
from app import demo, custom_css
from src.pipeline import get_cross_encoder

def preload_models():
    try:
        print("Preloading CrossEncoder model in background thread...")
        get_cross_encoder()
        print("CrossEncoder model preloaded successfully.")
    except Exception as e:
        print(f"Warning: failed to preload CrossEncoder model: {e}")

def main():
    # Start preloading CrossEncoder model in the background
    threading.Thread(target=preload_models, daemon=True).start()
    
    print("Starting Advanced RAG Gradio Web Interface...")
    demo.launch(
        share=False,
        theme=gr.themes.Soft(primary_hue="blue", secondary_hue="slate"),
        css=custom_css
    )

if __name__ == "__main__":
    main()