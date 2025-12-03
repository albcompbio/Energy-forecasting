import torch
import torch
# from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, AutoConfig # Not needed with ChronosPipeline
import pandas as pd
import numpy as np

from chronos import ChronosPipeline

class ChronosWrapper:
    def __init__(self, model_name="amazon/chronos-t5-small", device="cpu"):
        self.device = device
        print(f"Loading Chronos model: {model_name} on {device}...")
        self.pipeline = ChronosPipeline.from_pretrained(
            model_name,
            device_map=device,
            torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        )
        
    def predict_zero_shot(self, context_series, prediction_length):
        """
        Zero-shot prediction using Chronos.
        context_series: torch.tensor of shape (context_length,) or (batch_size, context_length)
        prediction_length: int, number of steps to forecast
        """
        # Ensure context is tensor
        if not isinstance(context_series, torch.Tensor):
            context_series = torch.tensor(context_series)
            
        # Chronos expects (batch_size, context_length)
        if context_series.ndim == 1:
            context_series = context_series.unsqueeze(0)
            
        forecast = self.pipeline.predict(
            context_series,
            prediction_length,
            num_samples=20,
            temperature=1.0,
            top_k=50,
            top_p=1.0,
        )
        
        # forecast shape: (batch_size, num_samples, prediction_length)
        # We take the median across samples for point forecast
        forecast_median = torch.quantile(forecast, 0.5, dim=1)
        
        return forecast_median.squeeze().cpu().numpy()

    def fine_tune(self, train_data):
        # Placeholder for fine-tuning logic
        pass

# Since installing chronos from source might be complex, we will try to use a library if available.
# If not, we will focus on the structure.
