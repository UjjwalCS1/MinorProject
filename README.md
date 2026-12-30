# 🌿 AI Based Medicinal Plant Identification

Identifies 40 Indian medicinal plant species from whole-plant photos using transfer learning and an ensemble of CNNs, with Grad-CAM explanations and a Streamlit web app.

## Results

Tested on 892 images from the DIMPSAR whole-plant set.

| Model | Validation acc. | Test acc. | Macro F1 |
|---|---|---|---|
| ResNet50V2 | 90.58% | 90.36% | 0.902 |
| DenseNet121 | 88.45% | 84.30% | 0.842 |
| EfficientNetB0 | 87.44% | 85.65% | 0.852 |
| MobileNetV2 | 86.55% | 87.22% | 0.871 |
| Xception | 85.99% | 83.74% | 0.841 |
| InceptionV3 | 82.74% | 83.74% | 0.839 |
| **Ensemble (top 3 by validation)** | – | **93.50%** | **0.933** |

Hardest species for the ensemble: Henna (F1 0.50) and Nagadali (F1 0.74).

![Model performance comparison](outputs_plant/results/03_model_performance_comparison.png)

![Validation accuracy curves](outputs_plant/results/04_validation_accuracy_curves.png)

## Dataset

DIMPSAR: 5,945 whole-plant images of 40 species, split 70/15/15 (stratified, seed 42).
The dataset is not included in this repository. Download it and place it like this:

```
Indian Medicinal Leaves Image Datasets/
└── Medicinal plant dataset/
    ├── <Species_1>/
    ├── <Species_2>/
    └── ...
```

## How It Works

1. Images are resized to 224×224 with padding.
2. Six ImageNet-pretrained CNNs are trained: first the classifier head (up to 20 epochs), then the last 30 layers (up to 5 epochs).
3. The three models with the best validation accuracy (ResNet50V2, DenseNet121, EfficientNetB0) are combined by averaging their probabilities.
4. Grad-CAM shows which image regions influenced ResNet50V2.

## Setup

```bash
git clone https://github.com/UjjwalCS1/MinorProject.git
cd MinorProject
python -m venv tf-env
tf-env\Scripts\activate          # Linux/macOS: source tf-env/bin/activate
pip install -r requirements.txt
```

## Usage

**1. Train:** place the dataset as shown above and run all cells in `plant_identification.ipynb`. The trained `.keras` models and `meta.json` are saved in `outputs_plant/`.

**2. Run the web app:**

```bash
streamlit run app.py
```

Upload or capture a photo to see the top 3 predictions, each model's answer and a Grad-CAM heatmap.

> The trained model files are not included in this repository because of their size, so run the notebook before starting the app.

## Project Structure

```
MinorProject/
├── plant_identification.ipynb   # training, evaluation, prediction
├── app.py                       # Streamlit web app
├── requirements.txt
└── outputs_plant/
    ├── meta.json                # class names and selected models
    └── results/                 # graphs, training histories, sample predictions
```

## Sample Grad-CAM

![Grad-CAM example](outputs_plant/results/gradcam_ResNet50V2_1830.png)

## Limitations

- Recognises only the 40 trained species; an unknown plant may still get a high score.
- The dataset includes augmented images, so test accuracy may be higher than real-world accuracy.
- Do not eat or use any plant as medicine based only on this tool.

## Reference

B. R. Pushpa and N. Shobha Rani, "DIMPSAR: Dataset for Indian medicinal plant species analysis and recognition," *Data in Brief*, vol. 49, 109388, 2023.

## Author

Ujjwal, B.Tech CSE, IIIT Ranchi
