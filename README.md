# Fashion Product Classifier

This project classifies fashion items from images using a PyTorch CNN trained on the Fashion-MNIST dataset. It tracks experiments and metrics with MLflow, tunes hyperparameters with Optuna, and serves predictions through a Streamlit web app.

## What's Included
- **`model.py`**: CNN architecture and the 10 Fashion-MNIST class labels.
- **`train.py`**: Training pipeline with data augmentation (`RandomHorizontalFlip`, `RandomAffine`), validation tracking, checkpoint saving (`best_fashion_model.pt`), and MLflow logging/registration.
- **`tune.py`**: Hyperparameter search using Optuna with nested MLflow runs.
- **`app.py`**: Streamlit app with two modes:
  - **Single Item**: Preprocesses images to 28x28 grayscale with square padding, checks inputs with a MobileNetV2 gatekeeper to reject non-fashion images, and combines the CNN with a MobileNetV2 prior for real-world photos.
  - **Outfit / Multi-Item**: Uses a pretrained Faster R-CNN detector to locate people and accessories (like handbags and backpacks) in full-outfit photos.

## Best Results
- Validation accuracy: **~90.73%** (after data augmentation and Optuna tuning).

## How to Run Locally on pc
```bash
# Install dependencies
pip install -r requirements.txt

# Train the model
python train.py --epochs 10 --lr 0.00178 --dropout 0.208 --batch-size 64

# Run Optuna tuning
python tune.py
#End
# Launch MLflow UI
mlflow ui --backend-store-uri sqlite:///mlflow.db

# Start the Streamlit app
streamlit run app.py
