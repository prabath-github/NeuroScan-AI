# BRISC2025 Streamlit classifier

This app loads the saved EfficientNet-B1 classification checkpoint and predicts one of the four classes. It does not train a model and does not use the U-Net++ segmentation checkpoint.

## Expected folder layout

```text
C:\BRAIN TUMOR PROJECT\
├── app.py
├── outputs\
│   ├── efficientnet_b1_classifier_best.pt
│   └── unetplusplus_efficientnet_b1_best.pt   (not used by this app)
└── ...
```

The `app.py` file in this project should be copied into the root of your existing project folder, next to `brisc_pipeline.py`. Keep the `outputs` folder in that same root folder. Alternatively, enter the checkpoint's full path in the app's sidebar.

## Install

Use the same Python environment in which PyTorch and Torchvision are installed. Install PyTorch/Torchvision using the command appropriate for your machine from https://pytorch.org/get-started/locally/ . Then run:

```powershell
pip install -r requirements_streamlit.txt
```

## Start the app

From the project folder:

```powershell
streamlit run app.py
```

Streamlit will print a local URL, usually `http://localhost:8501`, and open it in your browser.

## Notes

- Select `efficientnet_b1_classifier_best.pt`, not `unetplusplus_efficientnet_b1_best.pt`.
- The app uses the checkpoint's saved class order and input image size.
- It uses the same RGB resize and ImageNet normalization as the classification evaluation pipeline.
- The displayed value is the highest softmax score, not a medically validated or necessarily calibrated probability.
- This is a research/educational classifier, not a clinical diagnostic system.
- This app classifies the image only; it does not segment or mark tumor pixels.
