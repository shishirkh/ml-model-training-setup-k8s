# Use the official PyTorch image with CUDA support
FROM pytorch/pytorch:2.2.0-cuda11.8-cudnn8-runtime

# Set the working directory
WORKDIR /app

# Copy the training script into the container
COPY train.py /app/train.py

# Install any additional dependencies (if needed)
# RUN pip install -r requirements.txt

# Set the entry point to run the training script
ENTRYPOINT ["python", "train.py"]
